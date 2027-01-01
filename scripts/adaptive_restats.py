"""Phase 12: within-day adaptive recalibration.

Run from the repo root after the multi-seed sweep has left read-in
checkpoints in runs/seed_sweep/:

    python scripts/adaptive_restats.py

The deployed recipe (augmented backbone + restats) freezes the day's
z-scoring stats at the morning calibration block. But Phase 9 showed days
drift internally (S9's calibration tail said 0.42 while its eval recording
scored -0.51), so a morning-only stats fix leaves within-day drift on the
table. This phase keeps adapting the stats during the day, using only the
live spike stream -- no labels, nothing a deployed decoder would not have:

  static      morning stats, frozen (the Phase 11 recipe, recomputed here)
  ema         per-channel mean/var tracked by a causal EMA (halflife ~30 s),
              warm-started from the morning stats
  triggered   Phase 5 monitor watches the stream against the morning stats;
              on alarm, stats refresh from a trailing window

All three are causal: the prediction at bin t uses stats from bins < t.
Every strategy runs on each seed-sweep checkpoint, so the numbers come out
mean +/- std across 5 seeds. The read-in is the mean of the six held-in
read-ins (no per-day adaptation anywhere in this script).
"""
import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from scipy.signal import lfilter

from gru_baseline import channel_stats
from readin_gru import SessionDecoder, load_readin
from results import add_results_args, emit_results
from ridge_baseline import Recording, load_split, mean_r2, r2_by_session, session_index

STD_FLOOR = 1e-3


def ema_stats(spikes: np.ndarray, init_mean, init_var, halflife_bins: int):
    """Causal per-bin stats: the stats used at bin t were updated on bins < t.

    Mean and raw second moment follow an EMA warm-started at the morning
    values; variance is the EMA second moment minus the squared mean.
    Returns (means, stds), each (T, C), where row t is what bin t's z-score
    should use."""
    x = spikes.astype(np.float64)
    alpha = 1.0 - 0.5 ** (1.0 / halflife_bins)
    b, a = [alpha], [1.0, -(1.0 - alpha)]
    init_sq = np.asarray(init_var, dtype=np.float64) + np.asarray(init_mean, dtype=np.float64) ** 2
    zi = np.outer(np.asarray(init_mean, dtype=np.float64), [1.0 - alpha]).T
    means, _ = lfilter(b, a, x, axis=0, zi=zi)
    zi_sq = np.outer(init_sq, [1.0 - alpha]).T
    sq, _ = lfilter(b, a, x**2, axis=0, zi=zi_sq)

    # Shift by one bin: bin t uses the state after bin t-1; bin 0 uses the init.
    means = np.vstack([np.asarray(init_mean, dtype=np.float64), means[:-1]])
    sq = np.vstack([init_sq, sq[:-1]])
    var = np.maximum(sq - means**2, STD_FLOOR**2)
    return means, np.sqrt(var)


def triggered_stats(spikes, init_mean, init_std, monitor_halflife, threshold, window):
    """Morning stats until the drift monitor alarms; then refresh both mean
    and std from the trailing `window` bins and re-arm. Causal as above.
    Returns (means, stds, n_refreshes)."""
    x = spikes.astype(np.float64)
    n_bins, n_channels = x.shape
    alpha = 1.0 - 0.5 ** (1.0 / monitor_halflife)
    mean = np.asarray(init_mean, dtype=np.float64).copy()
    std = np.maximum(np.asarray(init_std, dtype=np.float64), STD_FLOOR)
    means = np.empty_like(x)
    stds = np.empty_like(x)
    ema = np.zeros(n_channels)
    refreshes = 0
    last_refresh = 0
    for t in range(n_bins):
        means[t], stds[t] = mean, std  # stats chosen before seeing bin t
        ema += alpha * ((x[t] - mean) / std - ema)
        corrected = ema / (1.0 - (1.0 - alpha) ** (t - last_refresh + 1))
        if np.abs(corrected).mean() > threshold and t - last_refresh >= window:
            tail = x[t - window + 1 : t + 1]
            mean = tail.mean(axis=0)
            std = np.maximum(tail.std(axis=0), STD_FLOOR)
            ema[:] = 0.0
            last_refresh = t
            refreshes += 1
    return means, stds, refreshes


def alarm_threshold(calib_spikes, day_mean, day_std, monitor_halflife, percentile):
    """The day's own healthy score distribution: monitor the calibration
    recording against its own stats, take a high percentile."""
    x = calib_spikes.astype(np.float64)
    alpha = 1.0 - 0.5 ** (1.0 / monitor_halflife)
    z = (x - day_mean) / np.maximum(day_std, STD_FLOOR)
    ema, _ = lfilter([alpha], [1.0, -(1.0 - alpha)], z, axis=0, zi=np.zeros((1, z.shape[1])))
    t = np.arange(1, len(x) + 1)
    corrected = ema / (1.0 - (1.0 - alpha) ** t)[:, None]
    scores = np.abs(corrected).mean(axis=1)
    warmup = min(monitor_halflife, len(scores) // 2)
    return float(np.percentile(scores[warmup:], percentile))


def predict_with_stats(decoder, spikes, means, stds) -> np.ndarray:
    """GRU forward pass with per-bin normalization stats."""
    z = ((spikes.astype(np.float64) - means) / stds).astype(np.float32)
    model = decoder.model
    model.eval()
    with torch.no_grad():
        out, _ = model(torch.from_numpy(z).unsqueeze(0))
    return out.squeeze(0).numpy() * decoder.y_scale


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--data-dir", type=Path, default=Path("data/000954"))
    parser.add_argument("--checkpoints", type=Path, nargs="+",
                        default=sorted(Path("runs/seed_sweep").glob("readin_s*.pt")),
                        help="read-in checkpoints; one result set per checkpoint")
    parser.add_argument("--ema-halflife", type=int, default=1500, help="stats EMA halflife (1500 = 30 s)")
    parser.add_argument("--monitor-halflife", type=int, default=500)
    parser.add_argument("--percentile", type=float, default=99.0)
    parser.add_argument("--window", type=int, default=1500, help="trailing refresh window in bins")
    add_results_args(parser)
    args = parser.parse_args()

    if not args.checkpoints:
        raise SystemExit("No checkpoints. Run the seed sweep (or scripts/readin_gru.py) first.")
    held_out = load_split(args.data_dir, "held-out-calib")
    if not held_out:
        raise SystemExit(f"Missing .nwb files under {args.data_dir}. Run scripts/download_h1.sh first.")
    by_session = defaultdict(list)
    for rec in held_out:
        by_session[rec.session].append(rec)

    strategies = ("static", "ema", "triggered")
    per_seed = {s: [] for s in strategies}  # list over checkpoints of mean R2
    per_session = {s: defaultdict(list) for s in strategies}
    refresh_counts = []
    for ckpt_path in args.checkpoints:
        model, mean, std, y_scale = load_readin(ckpt_path)
        scores = {s: {} for s in strategies}
        for session in sorted(by_session, key=session_index):
            calib, *evals = by_session[session]
            if not evals:
                continue
            model.add_session(session, model.mean_readin())
            day_mean, day_std = channel_stats([calib])
            day_var = day_std.astype(np.float64) ** 2
            decoder = SessionDecoder(model, session, day_mean, day_std, y_scale, "cpu")
            threshold = alarm_threshold(
                calib.spikes, day_mean, day_std, args.monitor_halflife, args.percentile
            )

            stats = {}
            n_bins = len(evals[0].spikes)
            stats["static"] = (np.tile(day_mean, (n_bins, 1)), np.tile(day_std, (n_bins, 1)))
            stats["ema"] = ema_stats(evals[0].spikes, day_mean, day_var, args.ema_halflife)
            m, s, refreshes = triggered_stats(
                evals[0].spikes, day_mean, day_std,
                args.monitor_halflife, threshold, args.window,
            )
            stats["triggered"] = (m, s)
            refresh_counts.append(refreshes)

            for strat in strategies:
                pred = predict_with_stats(decoder, evals[0].spikes, *stats[strat])
                shim = Recording(evals[0].name, session, evals[0].spikes, evals[0].kin,
                                 evals[0].eval_mask)
                r2 = r2_by_session(type("P", (), {"predict": lambda self, sp, p=pred: p})(),
                                   [shim])[session]
                scores[strat][session] = r2
                per_session[strat][session].append(r2)
        for strat in strategies:
            per_seed[strat].append(mean_r2(scores[strat]))
        print(f"{ckpt_path.name}: " + "   ".join(
            f"{s} {mean_r2(scores[s]):.3f}" for s in strategies))

    print(f"\n{'session':<9}" + "".join(f"{s:>20}" for s in strategies))
    for session in sorted(per_session["static"], key=session_index):
        row = "".join(
            f"{np.mean(per_session[s][session]):12.3f} ±{np.std(per_session[s][session]):.3f}"
            for s in strategies
        )
        print(f"{session:<9}{row}")
    print(f"{'mean':<9}" + "".join(
        f"{np.mean(per_seed[s]):12.3f} ±{np.std(per_seed[s]):.3f}" for s in strategies))
    print(f"\ntriggered refreshes per day: mean {np.mean(refresh_counts):.1f} "
          f"(of {len(refresh_counts)} day-seed runs)")

    emit_results(args, "adaptive_restats", {
        "per_seed": {s: per_seed[s] for s in strategies},
        "mean": {s: float(np.mean(per_seed[s])) for s in strategies},
        "std": {s: float(np.std(per_seed[s])) for s in strategies},
        "per_session": {
            s: {k: float(np.mean(v)) for k, v in per_session[s].items()} for s in strategies
        },
        "mean_refreshes": float(np.mean(refresh_counts)),
    })


if __name__ == "__main__":
    main()
