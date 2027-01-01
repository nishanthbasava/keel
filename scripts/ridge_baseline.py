"""Phase 1: ridge / Wiener-filter baseline on FALCON H1.

Run from the repo root after scripts/download_h1.sh:

    python scripts/ridge_baseline.py

A Wiener filter is linear regression from a short window of past spike counts
to the current velocity:

    v_t  ~=  b + sum_{k=0}^{L-1} W_k @ x_{t-k}

It is causal: the prediction at bin t only uses bins <= t. The weights come
from ridge regression fit on held-in-calib. The model is then scored

  1. on held-in-minival (short held-back slices of the days it trained on), and
  2. zero-shot on held-out-calib (later days, no adaptation).

The gap between 1 and 2 is the drift penalty the rest of Keel tries to close.
"""
import argparse
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from falcon_challenge.config import FalconTask
from falcon_challenge.dataloaders import load_nwb
from sklearn.metrics import r2_score

from inspect_h1 import recording_name

ALPHAS = (1e1, 1e2, 1e3, 1e4, 1e5)


@dataclass
class Recording:
    """One .nwb file: a continuous block recorded on one day."""

    name: str  # e.g. 'S0_set_1'
    session: str  # e.g. 'S0'
    spikes: np.ndarray  # (T, C) spike counts per 20 ms bin
    kin: np.ndarray  # (T, 7) velocity labels
    eval_mask: np.ndarray  # (T,) True where the benchmark scores predictions


def session_index(session: str) -> int:
    """'S10' -> 10, so sessions sort by day rather than alphabetically."""
    digits = "".join(ch for ch in session if ch.isdigit())
    return int(digits) if digits else -1


def load_split(data_dir: Path, split: str) -> list[Recording]:
    """Load every file in data_dir/sub-HumanPitt-<split>/, ordered by session then set."""
    recordings = []
    for fn in data_dir.glob(f"sub-HumanPitt-{split}/*.nwb"):
        spikes, kin, _, eval_mask = load_nwb(fn, FalconTask.h1)
        name = recording_name(fn)
        recordings.append(
            Recording(name, name.split("_set_")[0], spikes, kin, eval_mask.astype(bool))
        )
    return sorted(recordings, key=lambda r: (session_index(r.session), r.name))


def exclude_minival_bins(calib: list[Recording], minival: list[Recording]) -> int:
    """Mask minival's bins out of the matching calib recordings, in place.

    FALCON's held-in minival files are prefixes of the corresponding calib
    files (verified bit-for-bit), so training on full calib and validating on
    minival is train-set evaluation. Masking the prefix (rather than cutting
    the arrays) keeps those bins available as causal history. Returns the
    number of bins excluded.
    """
    by_name = {rec.name: rec for rec in minival}
    excluded = 0
    for rec in calib:
        mv = by_name.get(rec.name)
        if mv is None:
            continue
        n_bins = len(mv.spikes)
        if not np.array_equal(rec.spikes[:n_bins], mv.spikes):
            raise ValueError(f"{rec.name}: minival is not a prefix of calib")
        rec.eval_mask[:n_bins] = False
        excluded += n_bins
    return excluded


def lagged_features(spikes: np.ndarray, n_lags: int) -> np.ndarray:
    """Stack each bin with its n_lags - 1 predecessors: (T, C) -> (T, C * n_lags).

    Row t is [x_t, x_{t-1}, ..., x_{t-n_lags+1}]. Bins before the start of the
    recording are zeros, so the first rows see a shorter history. No future bins.
    """
    n_bins, n_channels = spikes.shape
    x = spikes.astype(np.float32)
    out = np.zeros((n_bins, n_channels * n_lags), dtype=np.float32)
    for lag in range(n_lags):
        out[lag:, lag * n_channels : (lag + 1) * n_channels] = x[: n_bins - lag]
    return out


def scored_rows(rec: Recording) -> np.ndarray:
    """Bins that count: inside the eval mask and with a finite label."""
    return rec.eval_mask & np.isfinite(rec.kin).all(axis=1)


class WienerFilter:
    """Ridge regression on lagged spike counts.

    fit() only accumulates the sufficient statistics (X'X, X'Y, sums), one
    recording at a time, so memory stays flat and trying another alpha in
    solve() is a single linear solve rather than a refit.
    """

    def __init__(self, n_lags: int):
        self.n_lags = n_lags
        self.n = 0
        self.xtx = self.xty = self.x_sum = self.y_sum = None
        self.weights = self.bias = None

    def fit(self, recordings: list[Recording]) -> "WienerFilter":
        for rec in recordings:
            rows = scored_rows(rec)
            x = lagged_features(rec.spikes, self.n_lags)[rows].astype(np.float64)
            y = rec.kin[rows].astype(np.float64)
            if self.xtx is None:
                n_features, n_out = x.shape[1], y.shape[1]
                self.xtx = np.zeros((n_features, n_features))
                self.xty = np.zeros((n_features, n_out))
                self.x_sum = np.zeros(n_features)
                self.y_sum = np.zeros(n_out)
            self.n += len(x)
            self.xtx += x.T @ x
            self.xty += x.T @ y
            self.x_sum += x.sum(axis=0)
            self.y_sum += y.sum(axis=0)
        return self

    def solve(self, alpha: float) -> "WienerFilter":
        """Closed-form ridge on mean-centred data; the bias is not penalised."""
        x_mean, y_mean = self.x_sum / self.n, self.y_sum / self.n
        cov_xx = self.xtx - self.n * np.outer(x_mean, x_mean)
        cov_xy = self.xty - self.n * np.outer(x_mean, y_mean)
        cov_xx[np.diag_indices_from(cov_xx)] += alpha
        self.weights = np.linalg.solve(cov_xx, cov_xy)  # (C * n_lags, 7)
        self.bias = y_mean - x_mean @ self.weights  # (7,)
        return self

    def predict(self, spikes: np.ndarray) -> np.ndarray:
        """(T, C) spike counts -> (T, 7) predicted velocities."""
        return lagged_features(spikes, self.n_lags) @ self.weights + self.bias


def r2_by_session(model: WienerFilter, recordings: list[Recording]) -> dict[str, float]:
    """Variance-weighted R^2 per session on scored bins (the FALCON metric)."""
    truth, pred = defaultdict(list), defaultdict(list)
    for rec in recordings:
        rows = scored_rows(rec)
        truth[rec.session].append(rec.kin[rows])
        pred[rec.session].append(model.predict(rec.spikes)[rows])
    return {
        session: r2_score(
            np.concatenate(truth[session]),
            np.concatenate(pred[session]),
            multioutput="variance_weighted",
        )
        for session in truth
    }


def mean_r2(scores: dict[str, float]) -> float:
    return float(np.mean(list(scores.values())))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--data-dir", type=Path, default=Path("data/000954"))
    parser.add_argument("--n-lags", type=int, default=20, help="history in 20 ms bins (20 = 400 ms)")
    args = parser.parse_args()

    train = load_split(args.data_dir, "held-in-calib")
    val = load_split(args.data_dir, "held-in-minival")
    held_out = load_split(args.data_dir, "held-out-calib")
    if not (train and val and held_out):
        raise SystemExit(
            f"Missing .nwb files for one of the H1 splits under {args.data_dir}. "
            "Run scripts/download_h1.sh first."
        )

    excluded = exclude_minival_bins(train, val)
    print(f"train {len(train)} recordings, minival {len(val)}, held-out {len(held_out)}")
    print(f"excluded {excluded} minival bins from training (minival is a prefix of calib)")
    print(f"features: {train[0].spikes.shape[1]} channels x {args.n_lags} lags\n")

    model = WienerFilter(args.n_lags).fit(train)

    # Pick the ridge strength on minival only; held-out stays untouched.
    val_r2 = {alpha: mean_r2(r2_by_session(model.solve(alpha), val)) for alpha in ALPHAS}
    for alpha, score in val_r2.items():
        print(f"  alpha {alpha:8.0e}   held-in minival R2 {score:.3f}")
    best_alpha = max(val_r2, key=val_r2.get)
    model.solve(best_alpha)
    print(f"\nbest alpha {best_alpha:.0e}\n")

    results = {
        "held-in minival": r2_by_session(model, val),
        "held-out zero-shot": r2_by_session(model, held_out),
    }
    for label, scores in results.items():
        print(f"{label}: mean R2 {mean_r2(scores):.3f}")
        for session, score in scores.items():
            print(f"  {session:<4} {score:6.3f}")
        print()

    gap = mean_r2(results["held-in minival"]) - mean_r2(results["held-out zero-shot"])
    print(f"drift gap (held-in minus held-out): {gap:.3f}")


if __name__ == "__main__":
    main()
