"""Phase 10: day-invariance augmentation on the raw GRU backbone.

Run from the repo root after scripts/download_h1.sh:

    python scripts/augment_gru.py

Phases 8-9 showed that nothing in held-in training rewards cross-day
robustness: every change that improved held-in traded zero-shot away. This
phase adds the reward directly. During training, each 256-bin chunk is
corrupted with the kinds of drift Phase 0 measured across real days:

  gain     per-channel multiplicative jitter, g ~ N(1, sigma_gain)
  offset   per-channel additive shift in train-SD units, d ~ N(0, sigma_off)
           (held-out days sit ~0.25 SDs from the training mean, Phase 5)
  drop     each channel replaced by its silent value with probability p
           (electrodes go quiet across days)

Corruptions are constant across time within a chunk -- drift is slow -- and
drawn fresh per chunk, in z-scored input space. Evaluation never augments.
Configs are selected on held-in minival as always; the number that matters
is zero-shot held-out, where augmentation should help rather than trade.
Best checkpoint goes to runs/gru_augment.pt.
"""
import argparse
from pathlib import Path

import numpy as np
import torch

from results import add_results_args, emit_results
from ridge_baseline import exclude_minival_bins, load_split, mean_r2, r2_by_session
from sweep_gru import DEFAULTS, fit_gru

CONFIGS = (
    {"name": "base"},
    {"name": "jitter-light", "gain": 0.1, "offset": 0.15, "drop": 0.02},
    {"name": "jitter-med", "gain": 0.2, "offset": 0.3, "drop": 0.05},
    {"name": "jitter-heavy", "gain": 0.3, "offset": 0.5, "drop": 0.10},
    {"name": "jitter-xheavy", "gain": 0.4, "offset": 0.7, "drop": 0.15},
    {"name": "jitter-xxheavy", "gain": 0.5, "offset": 1.0, "drop": 0.20},
)
AUG_DEFAULTS = {"gain": 0.0, "offset": 0.0, "drop": 0.0}


class DriftAugment:
    """Chunk-level drift corruption in z-scored input space."""

    def __init__(self, gain: float, offset: float, drop: float, mean, std):
        self.gain, self.offset, self.drop = gain, offset, drop
        # A dead channel emits zero counts, which z-scores to -mean/std.
        self.silent = torch.from_numpy((-np.asarray(mean) / np.asarray(std)).astype(np.float32))

    def __call__(self, x: torch.Tensor, rng: np.random.Generator) -> torch.Tensor:
        b, _, c = x.shape
        gain = torch.from_numpy(rng.normal(1.0, self.gain, (b, 1, c)).astype(np.float32))
        offset = torch.from_numpy(rng.normal(0.0, self.offset, (b, 1, c)).astype(np.float32))
        out = x * gain + offset
        if self.drop > 0:
            dead = torch.from_numpy(rng.random((b, 1, c)) < self.drop)
            out = torch.where(dead, self.silent.expand_as(out), out)
        return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--data-dir", type=Path, default=Path("data/000954"))
    parser.add_argument("--chunk-len", type=int, default=256)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--patience", type=int, default=8)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path, default=Path("runs/gru_augment.pt"))
    parser.add_argument("--only", default=None,
                        help="train just this config from the grid (e.g. jitter-heavy)")
    add_results_args(parser)
    args = parser.parse_args()

    configs = CONFIGS if args.only is None else tuple(c for c in CONFIGS if c["name"] == args.only)
    if not configs:
        raise SystemExit(f"no config named {args.only!r}; choices: {[c['name'] for c in CONFIGS]}")

    train = load_split(args.data_dir, "held-in-calib")
    val = load_split(args.data_dir, "held-in-minival")
    held_out = load_split(args.data_dir, "held-out-calib")
    if not (train and val and held_out):
        raise SystemExit(f"Missing .nwb files under {args.data_dir}. Run scripts/download_h1.sh first.")
    exclude_minival_bins(train, val)

    results = []
    for partial in configs:
        aug = {**AUG_DEFAULTS, **{k: v for k, v in partial.items() if k in AUG_DEFAULTS}}
        cfg = {**DEFAULTS, "name": partial["name"]}

        def make_augment(mean, std, aug=aug):
            if not any(aug.values()):
                return None
            return DriftAugment(aug["gain"], aug["offset"], aug["drop"], mean, std)

        decoder, minival, epoch = fit_gru(train, val, cfg, args, make_augment)
        zero_shot = mean_r2(r2_by_session(decoder, held_out))
        results.append((partial["name"], aug, decoder, minival, zero_shot))
        print(f"{partial['name']:<14} minival {minival:.3f} (epoch {epoch})   zero-shot {zero_shot:.3f}")

    name, aug, decoder, minival, zero_shot = max(results, key=lambda r: r[3])
    print(f"\nselected on minival: {name}")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "state_dict": decoder.model.state_dict(),
            "mean": decoder.mean,
            "std": decoder.std,
            "y_scale": decoder.y_scale,
            "augment": aug,
            "args": {"hidden": DEFAULTS["hidden"], "dropout": DEFAULTS["dropout"]},
            "minival_r2": minival,
        },
        args.out,
    )
    print(f"saved to {args.out}\n")

    for label, recs in (("held-in minival", val), ("held-out zero-shot", held_out)):
        scores = r2_by_session(decoder, recs)
        print(f"{label}: mean R2 {mean_r2(scores):.3f}")
        for session, score in scores.items():
            print(f"  {session:<4} {score:6.3f}")
        print()
    print(f"drift gap: {minival - zero_shot:.3f}")

    emit_results(args, "augment_gru", {
        "configs": {n: {"minival": mv, "zero_shot": zs} for n, _, _, mv, zs in results},
        "selected": name,
        "selected_minival": minival,
        "selected_zero_shot": zero_shot,
    })


if __name__ == "__main__":
    main()
