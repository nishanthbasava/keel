"""Phase 13: the deployed recipe as one streaming object.

Run from the repo root after the multi-seed sweep has left read-in
checkpoints in runs/seed_sweep/:

    python scripts/deploy_realtime.py

DeployedDecoder is the whole day lifecycle behind two calls:

    decoder = DeployedDecoder(checkpoint)        # augmented read-in backbone
    decoder.calibrate(morning_spikes)            # restats + arm the monitor
    velocity, score, alarmed = decoder.step(bin) # then, every 20 ms

calibrate() computes the day's z-scoring stats from the morning block
(restats, the Phase 11/12 winner) and sets the drift alarm threshold from
that block's own score distribution. step() is causal and stateful; the
monitor runs inside it as telemetry -- Phase 12 showed auto-refresh does not
pay on ~50 s recordings, so by default an alarm reports rather than acts.
--ema enables the slow stats EMA for long sessions (a no-op on this data).

This script validates the object the way Phase 6 validated the baseline:
streamed output must equal the Phase 12 batch computation, per-session R2
across the five seed checkpoints must reproduce the reported static column,
and the per-step latency must fit the 20 ms budget.
"""
import argparse
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from adaptive_restats import STD_FLOOR, alarm_threshold, predict_with_stats
from gru_baseline import channel_stats
from readin_gru import SessionDecoder, load_readin
from results import add_results_args, emit_results
from ridge_baseline import Recording, load_split, mean_r2, r2_by_session, session_index


class DeployedDecoder:
    """Augmented read-in backbone + restats + drift monitor, one bin at a time."""

    def __init__(self, checkpoint: Path, monitor_halflife: int = 500,
                 percentile: float = 99.0, ema_halflife: int | None = None):
        self.model, self.train_mean, self.train_std, self.y_scale = load_readin(checkpoint)
        self.model.add_session("deploy", self.model.mean_readin())
        self.model.eval()
        self.monitor_halflife = monitor_halflife
        self.percentile = percentile
        self.ema_alpha = None if ema_halflife is None else 1.0 - 0.5 ** (1.0 / ema_halflife)
        self.threshold = None

    def calibrate(self, spikes: np.ndarray) -> None:
        """Morning block in: day stats (restats) + alarm threshold, then reset."""
        day_mean, day_std = channel_stats([Recording("day", "day", spikes, None, None)])
        self.day_mean = day_mean.astype(np.float64)
        self.day_std = day_std.astype(np.float64)
        self.threshold = alarm_threshold(
            spikes, self.day_mean, self.day_std, self.monitor_halflife, self.percentile
        )
        self.reset()

    def reset(self) -> None:
        """Start of a recording: clear GRU state and the monitor EMA."""
        self.hidden = None
        self.mean = self.day_mean.copy()
        self.sq = self.day_std**2 + self.day_mean**2
        self.monitor_ema = np.zeros_like(self.day_mean)
        self.t = 0

    def _stats(self):
        if self.ema_alpha is None:
            return self.day_mean, self.day_std
        var = np.maximum(self.sq - self.mean**2, STD_FLOOR**2)
        return self.mean, np.sqrt(var)

    def step(self, spike_bin: np.ndarray):
        """One 20 ms bin -> (velocity, drift score, alarmed)."""
        x = spike_bin.astype(np.float64)
        mean, std = self._stats()  # stats from bins < t: causal
        z = (x - mean) / std

        self.monitor_ema += (1.0 - 0.5 ** (1.0 / self.monitor_halflife)) * (z - self.monitor_ema)
        self.t += 1
        corrected = self.monitor_ema / (1.0 - (0.5 ** (1.0 / self.monitor_halflife)) ** self.t)
        score = float(np.abs(corrected).mean())
        alarmed = self.threshold is not None and score > self.threshold

        if self.ema_alpha is not None:
            self.mean += self.ema_alpha * (x - self.mean)
            self.sq += self.ema_alpha * (x**2 - self.sq)

        with torch.no_grad():
            out, self.hidden = self.model(
                torch.from_numpy(z.astype(np.float32)).view(1, 1, -1), "deploy", self.hidden
            )
        return out.view(-1).numpy() * self.y_scale, score, alarmed

    def run(self, spikes: np.ndarray) -> np.ndarray:
        self.reset()
        return np.stack([self.step(b)[0] for b in spikes])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--data-dir", type=Path, default=Path("data/000954"))
    parser.add_argument("--checkpoints", type=Path, nargs="+",
                        default=sorted(Path("runs/seed_sweep").glob("readin_s*.pt")))
    parser.add_argument("--ema", action="store_true", help="slow stats EMA for long sessions")
    parser.add_argument("--threads", type=int, default=1)
    add_results_args(parser)
    args = parser.parse_args()

    torch.set_num_threads(args.threads)
    if not args.checkpoints:
        raise SystemExit("No checkpoints. Run the seed sweep (or scripts/readin_gru.py) first.")
    held_out = load_split(args.data_dir, "held-out-calib")
    if not held_out:
        raise SystemExit(f"Missing .nwb files under {args.data_dir}. Run scripts/download_h1.sh first.")
    by_session = defaultdict(list)
    for rec in held_out:
        by_session[rec.session].append(rec)

    per_seed, per_session = [], defaultdict(list)
    worst = 0.0
    decoder = None
    for ckpt in args.checkpoints:
        decoder = DeployedDecoder(ckpt, ema_halflife=1500 if args.ema else None)
        scores = {}
        for session in sorted(by_session, key=session_index):
            calib, *evals = by_session[session]
            if not evals:
                continue
            decoder.calibrate(calib.spikes)
            streamed = decoder.run(evals[0].spikes)

            if not args.ema:  # batch reference exists only for static stats
                n_bins = len(evals[0].spikes)
                ref = predict_with_stats(
                    SessionDecoder(decoder.model, "deploy", decoder.day_mean.astype(np.float32),
                                   decoder.day_std.astype(np.float32), decoder.y_scale, "cpu"),
                    evals[0].spikes,
                    np.tile(decoder.day_mean, (n_bins, 1)), np.tile(decoder.day_std, (n_bins, 1)),
                )
                worst = max(worst, float(np.abs(streamed - ref).max()))

            scores[session] = r2_by_session(
                type("P", (), {"predict": lambda self, sp, p=streamed: p})(), [evals[0]]
            )[session]
            per_session[session].append(scores[session])
        per_seed.append(mean_r2(scores))
        print(f"{ckpt.name}: mean R2 {per_seed[-1]:.3f}")

    print(f"\nfidelity: max |streamed - batch| = {worst:.2e}" if not args.ema else "")
    print(f"{'session':<9}{'R2':>16}")
    for session in sorted(per_session, key=session_index):
        print(f"{session:<9}{np.mean(per_session[session]):9.3f} ±{np.std(per_session[session]):.3f}")
    print(f"{'mean':<9}{np.mean(per_seed):9.3f} ±{np.std(per_seed):.3f}"
          f"   (Phase 12 static: 0.339 ± 0.010)")

    # Latency on one recording, after warmup.
    rec = held_out[0]
    decoder.calibrate(rec.spikes)
    for b in rec.spikes[:100]:
        decoder.step(b)
    decoder.reset()
    times = np.empty(len(rec.spikes))
    for i, b in enumerate(rec.spikes):
        start = time.perf_counter()
        decoder.step(b)
        times[i] = time.perf_counter() - start
    ms = times * 1e3
    print(f"\nlatency ({args.threads} thread(s)): mean {ms.mean():.3f} ms   "
          f"p99 {np.percentile(ms, 99):.3f} ms   max {ms.max():.3f} ms   "
          f"(p99 = {np.percentile(ms, 99) / 20:.1%} of the 20 ms budget)")

    emit_results(args, "deploy_realtime", {
        "per_seed": per_seed,
        "mean": float(np.mean(per_seed)),
        "std": float(np.std(per_seed)),
        "per_session": {k: float(np.mean(v)) for k, v in per_session.items()},
        "fidelity_max_diff": worst,
        "latency_ms_p99": float(np.percentile(ms, 99)),
    })


if __name__ == "__main__":
    main()
