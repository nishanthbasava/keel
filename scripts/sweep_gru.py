"""Phase 8: GRU input and capacity sweep on FALCON H1.

Run from the repo root after scripts/download_h1.sh:

    python scripts/sweep_gru.py

Phase 3's GRU reads raw spike counts. Raw 20 ms counts are nearly Poisson,
so the input is dominated by shot noise; FALCON's own baselines smooth
spikes before decoding. This phase sweeps a handful of input transforms and
capacity changes, each trained exactly like Phase 3 (seed 0, early stop on
leak-free minival) with the rest of the recipe frozen:

  base          Phase 3 reproduction (raw counts, hidden 256)
  smooth4       causal EMA on counts, 80 ms halflife
  smooth8       causal EMA, 160 ms halflife
  smooth4-sqrt  sqrt(counts) then 80 ms EMA (variance stabilisation)
  smooth4-h512  80 ms EMA, hidden 512, dropout 0.3
  smooth4-wd    80 ms EMA, weight decay 1e-4

The winner is picked on held-in minival; zero-shot held-out is reported for
all configs but never used for selection. Both transforms are causal and
O(channels) per bin, so anything chosen here streams through the Phase 6
real-time path unchanged. Best checkpoint goes to runs/gru_sweep.pt with
the transform recorded.
"""
import argparse
import copy
from pathlib import Path

import numpy as np
import torch
from scipy.signal import lfilter

from gru_baseline import (
    GRUDecoder,
    TorchDecoder,
    channel_stats,
    label_scale,
    make_chunks,
    train_epoch,
)
from results import add_results_args, emit_results
from ridge_baseline import (
    Recording,
    exclude_minival_bins,
    load_split,
    mean_r2,
    r2_by_session,
)

CONFIGS = (
    {"name": "base"},
    {"name": "smooth4", "smooth": 4},
    {"name": "smooth8", "smooth": 8},
    {"name": "smooth4-sqrt", "smooth": 4, "sqrt": True},
    {"name": "smooth4-h512", "smooth": 4, "hidden": 512, "dropout": 0.3},
    {"name": "smooth4-wd", "smooth": 4, "weight_decay": 1e-4},
)
DEFAULTS = {"smooth": 0, "sqrt": False, "hidden": 256, "dropout": 0.2, "weight_decay": 0.0}


def smooth_spikes(spikes: np.ndarray, halflife_bins: int) -> np.ndarray:
    """Causal EMA over time, per channel. halflife 0 = identity."""
    x = spikes.astype(np.float32)
    if halflife_bins <= 0:
        return x
    alpha = 1.0 - 0.5 ** (1.0 / halflife_bins)
    return lfilter([alpha], [1.0, -(1.0 - alpha)], x, axis=0).astype(np.float32)


def transform_recordings(recordings, smooth: int, use_sqrt: bool):
    """Apply sqrt and/or smoothing to spikes; labels and masks untouched."""
    if not smooth and not use_sqrt:
        return recordings
    out = []
    for rec in recordings:
        spikes = rec.spikes.astype(np.float32)
        if use_sqrt:
            spikes = np.sqrt(spikes)
        spikes = smooth_spikes(spikes, smooth)
        out.append(Recording(rec.name, rec.session, spikes, rec.kin, rec.eval_mask))
    return out


def fit_gru(train, val, cfg: dict, args, make_augment=None) -> tuple[TorchDecoder, float, int]:
    """Phase 3 training recipe under one config. Returns (decoder, best minival R2, epoch).

    make_augment, if given, is called with (mean, std) and returns an
    augment(x, rng) callable passed through to train_epoch."""
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)

    mean, std = channel_stats(train)
    y_scale = label_scale(train)
    chunks = make_chunks(train, mean, std, y_scale, args.chunk_len)
    n_channels, n_out = train[0].spikes.shape[1], train[0].kin.shape[1]

    model = GRUDecoder(n_channels, n_out, cfg["hidden"], cfg["dropout"])
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=cfg["weight_decay"])
    decoder = TorchDecoder(model, mean, std, y_scale, "cpu")
    augment = make_augment(mean, std) if make_augment is not None else None

    best_r2, best_state, best_epoch = -np.inf, None, -1
    for epoch in range(args.epochs):
        train_epoch(model, chunks, optimizer, args.batch_size, rng, "cpu", augment)
        val_r2 = mean_r2(r2_by_session(decoder, val))
        if val_r2 > best_r2:
            best_r2, best_state, best_epoch = val_r2, copy.deepcopy(model.state_dict()), epoch
        if epoch - best_epoch >= args.patience:
            break
    model.load_state_dict(best_state)
    return decoder, best_r2, best_epoch


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--data-dir", type=Path, default=Path("data/000954"))
    parser.add_argument("--chunk-len", type=int, default=256)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--patience", type=int, default=8)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path, default=Path("runs/gru_sweep.pt"))
    add_results_args(parser)
    args = parser.parse_args()

    raw_train = load_split(args.data_dir, "held-in-calib")
    raw_val = load_split(args.data_dir, "held-in-minival")
    raw_held_out = load_split(args.data_dir, "held-out-calib")
    if not (raw_train and raw_val and raw_held_out):
        raise SystemExit(f"Missing .nwb files under {args.data_dir}. Run scripts/download_h1.sh first.")
    exclude_minival_bins(raw_train, raw_val)

    results = []
    for partial in CONFIGS:
        cfg = {**DEFAULTS, **partial}
        train = transform_recordings(raw_train, cfg["smooth"], cfg["sqrt"])
        val = transform_recordings(raw_val, cfg["smooth"], cfg["sqrt"])
        held_out = transform_recordings(raw_held_out, cfg["smooth"], cfg["sqrt"])

        decoder, minival, epoch = fit_gru(train, val, cfg, args)
        zero_shot = mean_r2(r2_by_session(decoder, held_out))
        results.append((cfg, decoder, minival, zero_shot))
        print(f"{cfg['name']:<14} minival {minival:.3f} (epoch {epoch})   zero-shot {zero_shot:.3f}")

    best_cfg, best_decoder, best_minival, best_zs = max(results, key=lambda r: r[2])
    print(f"\nselected on minival: {best_cfg['name']}")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "state_dict": best_decoder.model.state_dict(),
            "mean": best_decoder.mean,
            "std": best_decoder.std,
            "y_scale": best_decoder.y_scale,
            "transform": {"smooth": best_cfg["smooth"], "sqrt": best_cfg["sqrt"]},
            "args": {"hidden": best_cfg["hidden"], "dropout": best_cfg["dropout"]},
            "minival_r2": best_minival,
        },
        args.out,
    )
    print(f"saved to {args.out}\n")

    held_out = transform_recordings(raw_held_out, best_cfg["smooth"], best_cfg["sqrt"])
    val = transform_recordings(raw_val, best_cfg["smooth"], best_cfg["sqrt"])
    for label, recs in (("held-in minival", val), ("held-out zero-shot", held_out)):
        scores = r2_by_session(best_decoder, recs)
        print(f"{label}: mean R2 {mean_r2(scores):.3f}")
        for session, score in scores.items():
            print(f"  {session:<4} {score:6.3f}")
        print()
    print(f"drift gap: {best_minival - best_zs:.3f}")

    emit_results(args, "sweep_gru", {
        "configs": {cfg["name"]: {"minival": mv, "zero_shot": zs} for cfg, _, mv, zs in results},
        "selected": best_cfg["name"],
        "selected_minival": best_minival,
        "selected_zero_shot": best_zs,
    })


if __name__ == "__main__":
    main()
