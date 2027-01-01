"""Export demo traces for the docs/ page (arm replay + dashboard).

Run from the repo root after the seed sweep:

    python scripts/export_demo.py

Writes docs/demo_data.json: for each demo session, the true 7-D velocities
and two decoded versions from the same checkpoint — "adapted" (morning
restats, the deployed recipe) and "frozen" (training stats, no per-day
calibration) — plus the streaming drift score and the day's alarm threshold.
The adapted/frozen pair is what makes drift visible in the demo: same
weights, same day, only the ~50 s stats refresh differs.
"""
import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from sklearn.metrics import r2_score

from adaptive_restats import predict_with_stats
from deploy_realtime import DeployedDecoder
from readin_gru import SessionDecoder
from ridge_baseline import load_split, scored_rows

DIM_NAMES = ["tx", "ty", "tz", "rx", "g1", "g2", "g3"]


def r2(kin, pred, rows) -> float:
    return float(r2_score(kin[rows], pred[rows], multioutput="variance_weighted"))


def trace(values: np.ndarray) -> list:
    """Velocities x1000 at 3 decimals; NaN -> None for JSON."""
    out = np.round(values * 1000.0, 3)
    return [[None if not np.isfinite(v) else float(v) for v in row] for row in out]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--data-dir", type=Path, default=Path("data/000954"))
    parser.add_argument("--checkpoint", type=Path, default=Path("runs/seed_sweep/readin_s0.pt"))
    parser.add_argument("--sessions", nargs="+", default=["S11", "S6"])
    parser.add_argument("--bins", type=int, default=1250, help="trace length (1250 = 25 s)")
    parser.add_argument("--out", type=Path, default=Path("docs/demo_data.json"))
    args = parser.parse_args()

    held_out = load_split(args.data_dir, "held-out-calib")
    by_session = defaultdict(list)
    for rec in held_out:
        by_session[rec.session].append(rec)

    decoder = DeployedDecoder(args.checkpoint)
    out = {"dims": DIM_NAMES, "bin_s": 0.02, "sessions": {}}
    for session in args.sessions:
        calib, ev = by_session[session][0], by_session[session][1]
        decoder.calibrate(calib.spikes)
        n_bins = len(ev.spikes)

        def batch(mean, std):
            shim = SessionDecoder(decoder.model, "deploy", mean.astype(np.float32),
                                  std.astype(np.float32), decoder.y_scale, "cpu")
            return predict_with_stats(shim, ev.spikes,
                                      np.tile(mean, (n_bins, 1)), np.tile(std, (n_bins, 1)))

        adapted = batch(decoder.day_mean, decoder.day_std)
        frozen = batch(decoder.train_mean.astype(np.float64), decoder.train_std.astype(np.float64))

        decoder.reset()
        scores = np.array([decoder.step(b)[1] for b in ev.spikes])

        rows = scored_rows(ev)
        keep = slice(0, min(n_bins, args.bins))
        out["sessions"][session] = {
            "r2_adapted": round(r2(ev.kin, adapted, rows), 3),
            "r2_frozen": round(r2(ev.kin, frozen, rows), 3),
            "threshold": round(float(decoder.threshold), 4),
            "true": trace(ev.kin[keep]),
            "adapted": trace(adapted[keep]),
            "frozen": trace(frozen[keep]),
            "drift": [round(float(s), 4) for s in scores[keep][::5]],
        }
        print(f"{session}: adapted R2 {out['sessions'][session]['r2_adapted']:.3f}   "
              f"frozen R2 {out['sessions'][session]['r2_frozen']:.3f}")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out))
    print(f"wrote {args.out} ({args.out.stat().st_size // 1024} KB)")


if __name__ == "__main__":
    main()
