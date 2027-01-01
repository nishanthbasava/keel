"""Phase 5: online drift monitor on FALCON H1.

Run from the repo root after scripts/gru_baseline.py has saved a checkpoint:

    python scripts/drift_monitor.py

Phases 0-4 established that cross-day drift is large, mostly a mean shift in
the inputs, and that recalibrating on ~50 s of same-day data recovers much of
it. The missing piece for a deployed decoder is knowing *when* to
recalibrate. This phase is that signal.

The monitor is causal and O(channels) per bin, cheap enough for a real-time
loop. It keeps a bias-corrected exponential moving average of the z-scored
spike counts (z-scored with the decoder's own training stats). In
distribution that EMA hovers near zero; under drift it tracks the input mean
shift. The score at bin t is the mean absolute EMA across channels: "how far
has the average channel moved, in training standard deviations."

Calibration and validation, with no use of held-out labels:

  - The alarm threshold is the 99th percentile of the score on held-in-calib
    (what the monitor would see on a healthy day).
  - Validation correlates each session's mean score with the frozen Phase 3
    GRU's actual zero-shot R2 on that session. A useful monitor ranks bad
    days worse; the labels are only used after the fact to check that.
"""
import argparse
import time
from pathlib import Path

import numpy as np

from gru_baseline import load_decoder
from ridge_baseline import (
    Recording,
    exclude_minival_bins,
    load_split,
    mean_r2,
    r2_by_session,
    session_index,
)


class DriftMonitor:
    """Streaming input-shift score against a decoder's training stats."""

    def __init__(self, mean: np.ndarray, std: np.ndarray, halflife_bins: int = 500):
        self.mean = np.asarray(mean, dtype=np.float64)
        self.std = np.asarray(std, dtype=np.float64)
        self.alpha = 1.0 - 0.5 ** (1.0 / halflife_bins)
        self.halflife_bins = halflife_bins
        self.reset()

    def reset(self) -> None:
        self.ema = np.zeros_like(self.mean)
        self.t = 0

    def update(self, spike_bin: np.ndarray) -> float:
        """Feed one bin of raw spike counts, get the current drift score."""
        z = (spike_bin - self.mean) / self.std
        self.ema += self.alpha * (z - self.ema)
        self.t += 1
        corrected = self.ema / (1.0 - (1.0 - self.alpha) ** self.t)  # EMA warmup bias
        return float(np.abs(corrected).mean())

    def scores(self, spikes: np.ndarray) -> np.ndarray:
        """Run a whole recording through update(), one bin at a time."""
        self.reset()
        return np.array([self.update(b) for b in spikes.astype(np.float64)])


def steady_scores(monitor: DriftMonitor, rec: Recording) -> np.ndarray:
    """Scores after one halflife of warmup (short recordings keep the tail half)."""
    scores = monitor.scores(rec.spikes)
    warmup = min(monitor.halflife_bins, len(scores) // 2)
    return scores[warmup:]


def calibration_scores(monitor: DriftMonitor, rec: Recording) -> np.ndarray:
    """steady_scores restricted to eval-masked bins. With exclude_minival_bins
    applied, this keeps the alarm threshold disjoint from the minival bins the
    held-in rows are scored on."""
    scores = monitor.scores(rec.spikes)
    keep = rec.eval_mask.copy()
    keep[: min(monitor.halflife_bins, len(scores) // 2)] = False
    return scores[keep]


def spearman(x: np.ndarray, y: np.ndarray) -> float:
    """Rank correlation; enough signal for 13 sessions without pulling in scipy."""
    rank = lambda v: np.argsort(np.argsort(v)).astype(np.float64)  # noqa: E731
    return float(np.corrcoef(rank(np.asarray(x)), rank(np.asarray(y)))[0, 1])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--data-dir", type=Path, default=Path("data/000954"))
    parser.add_argument("--checkpoint", type=Path, default=Path("runs/gru_baseline.pt"))
    parser.add_argument("--halflife", type=int, default=500, help="EMA halflife in 20 ms bins (500 = 10 s)")
    parser.add_argument("--percentile", type=float, default=99.0, help="held-in percentile for the alarm")
    args = parser.parse_args()

    if not args.checkpoint.exists():
        raise SystemExit(f"No checkpoint at {args.checkpoint}. Run scripts/gru_baseline.py first.")
    decoder = load_decoder(args.checkpoint)
    train = load_split(args.data_dir, "held-in-calib")
    val = load_split(args.data_dir, "held-in-minival")
    held_out = load_split(args.data_dir, "held-out-calib")
    if not (train and val and held_out):
        raise SystemExit(f"Missing .nwb files under {args.data_dir}. Run scripts/download_h1.sh first.")
    exclude_minival_bins(train, val)

    monitor = DriftMonitor(decoder.mean, decoder.std, args.halflife)

    # Alarm threshold: what the monitor sees on the days the decoder trained on.
    held_in_scores = np.concatenate([calibration_scores(monitor, rec) for rec in train])
    threshold = float(np.percentile(held_in_scores, args.percentile))
    print(
        f"threshold: {args.percentile:.0f}th percentile of held-in scores = {threshold:.3f} "
        f"(median {np.median(held_in_scores):.3f})\n"
    )

    # Decoding quality to validate against: frozen Phase 3 GRU, per session.
    r2 = r2_by_session(decoder, val)
    r2.update(r2_by_session(decoder, held_out))

    per_session_score: dict[str, list[np.ndarray]] = {}
    for rec in val + held_out:
        per_session_score.setdefault(rec.session, []).append(steady_scores(monitor, rec))

    print(f"{'session':<8}{'split':<10}{'score':>8}{'> thr':>8}{'GRU R2':>8}")
    rows = []
    for session in sorted(per_session_score, key=session_index):
        scores = np.concatenate(per_session_score[session])
        flagged = float((scores > threshold).mean())
        split = "held-in" if session_index(session) <= 5 else "held-out"
        rows.append((session, split, float(scores.mean()), flagged, r2[session]))
        print(f"{session:<8}{split:<10}{scores.mean():8.3f}{flagged:8.0%}{r2[session]:8.3f}")

    held_in_rows = [r for r in rows if r[1] == "held-in"]
    held_out_rows = [r for r in rows if r[1] == "held-out"]
    print(f"\nheld-in:  mean score {np.mean([r[2] for r in held_in_rows]):.3f}, "
          f"flagged {np.mean([r[3] for r in held_in_rows]):.0%}, "
          f"mean R2 {mean_r2({r[0]: r[4] for r in held_in_rows}):.3f}")
    print(f"held-out: mean score {np.mean([r[2] for r in held_out_rows]):.3f}, "
          f"flagged {np.mean([r[3] for r in held_out_rows]):.0%}, "
          f"mean R2 {mean_r2({r[0]: r[4] for r in held_out_rows}):.3f}")

    score_vec = np.array([r[2] for r in rows])
    r2_vec = np.array([r[4] for r in rows])
    print(f"\ndrift score vs GRU R2 across {len(rows)} sessions: "
          f"pearson {np.corrcoef(score_vec, r2_vec)[0, 1]:.2f}, "
          f"spearman {spearman(score_vec, r2_vec):.2f}")

    # Real-time cost of one update() call.
    bins = held_out[0].spikes.astype(np.float64)[:2000]
    monitor.reset()
    start = time.perf_counter()
    for b in bins:
        monitor.update(b)
    per_bin_us = (time.perf_counter() - start) / len(bins) * 1e6
    print(f"monitor cost: {per_bin_us:.0f} us per 20 ms bin")


if __name__ == "__main__":
    main()
