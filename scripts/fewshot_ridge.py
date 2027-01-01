"""Phase 2: few-shot ridge on FALCON H1 held-out days.

Run from the repo root after scripts/download_h1.sh:

    python scripts/fewshot_ridge.py

Phase 1 showed the frozen ridge decoder is useless on held-out days (zero-shot
R2 ~ 0). Here each held-out day gets its ~50 s calibration recording back, and
we measure how much of the drift gap that recovers under three adaptation
strategies, against the zero-shot reference:

  zero-shot   frozen Phase 1 model, no adaptation (reference)
  recenter    frozen weights, bias refit from the day's calibration means
  scratch     ridge fit on the day's calibration recording alone
  blend       held-in sufficient statistics plus the day's statistics
              upweighted by w, solved together

Protocol: each held-out session has two recordings. The first (set_1) is the
day's calibration data; the second is the local stand-in for that day's hidden
eval data and is only ever scored, never fit. Per-session hyperparameters
(alpha, w) are picked on the last 20% of the calibration recording, then the
model is refit on the whole recording with the winners. The real FALCON
held-out eval data is private, so these numbers are a local proxy.
"""
import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np

from ridge_baseline import (
    ALPHAS,
    Recording,
    WienerFilter,
    exclude_minival_bins,
    lagged_features,
    load_split,
    mean_r2,
    r2_by_session,
    scored_rows,
    session_index,
)

SCRATCH_ALPHAS = (1e2, 1e3, 1e4, 1e5, 1e6)
BLEND_ALPHAS = (1e2, 1e3, 1e4)
BLEND_WEIGHTS = (1, 10, 50, 200)
STRATEGIES = ("zero-shot", "recenter", "scratch", "blend")


def split_recording(rec: Recording, frac: float) -> tuple[Recording, Recording]:
    """Split one recording in time: (first frac of bins, the rest).

    Both halves keep the full spike array so lagged features still see their
    history; only the eval mask is cut, which controls fitting and scoring.
    """
    boundary = int(len(rec.spikes) * frac)
    head_mask, tail_mask = rec.eval_mask.copy(), rec.eval_mask.copy()
    head_mask[boundary:] = False
    tail_mask[:boundary] = False
    head = Recording(rec.name, rec.session, rec.spikes, rec.kin, head_mask)
    tail = Recording(rec.name, rec.session, rec.spikes, rec.kin, tail_mask)
    return head, tail


def recenter(model: WienerFilter, recordings: list[Recording]) -> WienerFilter:
    """Keep the weights, refit only the bias from the recordings' means."""
    x_sum = y_sum = n = 0
    for rec in recordings:
        rows = scored_rows(rec)
        x_sum = x_sum + lagged_features(rec.spikes, model.n_lags)[rows].sum(axis=0, dtype=np.float64)
        y_sum = y_sum + rec.kin[rows].sum(axis=0, dtype=np.float64)
        n += rows.sum()
    adapted = WienerFilter(model.n_lags)
    adapted.weights = model.weights
    adapted.bias = y_sum / n - (x_sum / n) @ model.weights
    return adapted


def combine(base: WienerFilter, extra: WienerFilter, weight: float) -> WienerFilter:
    """Pool two fits' sufficient statistics, the second weighted by `weight`.

    Solving the result is ridge on the union of both training sets with every
    sample from `extra` counted `weight` times.
    """
    pooled = WienerFilter(base.n_lags)
    pooled.n = base.n + weight * extra.n
    pooled.xtx = base.xtx + weight * extra.xtx
    pooled.xty = base.xty + weight * extra.xty
    pooled.x_sum = base.x_sum + weight * extra.x_sum
    pooled.y_sum = base.y_sum + weight * extra.y_sum
    return pooled


def calibration_r2(model: WienerFilter, tail: Recording) -> float:
    """Validation score for hyperparameter picks: R2 on the calibration tail."""
    return mean_r2(r2_by_session(model, [tail]))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--data-dir", type=Path, default=Path("data/000954"))
    parser.add_argument("--n-lags", type=int, default=20, help="history in 20 ms bins (20 = 400 ms)")
    parser.add_argument("--val-frac", type=float, default=0.2, help="tail of calib used to pick hypers")
    args = parser.parse_args()

    train = load_split(args.data_dir, "held-in-calib")
    val = load_split(args.data_dir, "held-in-minival")
    held_out = load_split(args.data_dir, "held-out-calib")
    if not (train and val and held_out):
        raise SystemExit(
            f"Missing .nwb files for one of the H1 splits under {args.data_dir}. "
            "Run scripts/download_h1.sh first."
        )

    # Phase 1 base model: fit on held-in-calib, alpha picked on held-in minival.
    exclude_minival_bins(train, val)
    base = WienerFilter(args.n_lags).fit(train)
    minival_r2 = {alpha: mean_r2(r2_by_session(base.solve(alpha), val)) for alpha in ALPHAS}
    base_alpha = max(minival_r2, key=minival_r2.get)
    base.solve(base_alpha)
    print(f"base model: alpha {base_alpha:.0e}, held-in minival R2 {minival_r2[base_alpha]:.3f}\n")

    by_session = defaultdict(list)
    for rec in held_out:
        by_session[rec.session].append(rec)

    scores = defaultdict(dict)  # strategy -> session -> eval R2
    for session in sorted(by_session, key=session_index):
        calib, *evals = by_session[session]
        if not evals:
            print(f"{session}: only one recording, skipping (nothing left to score)")
            continue
        head, tail = split_recording(calib, 1 - args.val_frac)
        sess_head = WienerFilter(args.n_lags).fit([head])
        sess_full = WienerFilter(args.n_lags).fit([calib])

        # scratch: this day's calibration data only
        scratch_val = {a: calibration_r2(sess_head.solve(a), tail) for a in SCRATCH_ALPHAS}
        scratch_alpha = max(scratch_val, key=scratch_val.get)

        # blend: held-in statistics + upweighted day statistics
        blend_val = {}
        for w in BLEND_WEIGHTS:
            pooled = combine(base, sess_head, w)
            for a in BLEND_ALPHAS:
                blend_val[(w, a)] = calibration_r2(pooled.solve(a), tail)
        blend_w, blend_alpha = max(blend_val, key=blend_val.get)

        models = {
            "zero-shot": base,
            "recenter": recenter(base, [calib]),
            "scratch": sess_full.solve(scratch_alpha),
            "blend": combine(base, sess_full, blend_w).solve(blend_alpha),
        }
        for strategy, model in models.items():
            scores[strategy][session] = mean_r2(r2_by_session(model, evals))

        print(
            f"{session}: scratch alpha {scratch_alpha:.0e}, blend w {blend_w} alpha {blend_alpha:.0e}   "
            + "   ".join(f"{s} {scores[s][session]:6.3f}" for s in STRATEGIES)
        )

    print(f"\n{'session':<8}" + "".join(f"{s:>11}" for s in STRATEGIES))
    for session in sorted(scores["zero-shot"], key=session_index):
        print(f"{session:<8}" + "".join(f"{scores[s][session]:11.3f}" for s in STRATEGIES))
    print(f"{'mean':<8}" + "".join(f"{mean_r2(scores[s]):11.3f}" for s in STRATEGIES))

    best = max(STRATEGIES, key=lambda s: mean_r2(scores[s]))
    gap = minival_r2[base_alpha] - mean_r2(scores[best])
    print(f"\nremaining gap to held-in minival (best strategy = {best}): {gap:.3f}")


if __name__ == "__main__":
    main()
