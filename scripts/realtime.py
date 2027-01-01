"""Phase 6: real-time inference path on FALCON H1.

Run from the repo root after scripts/gru_baseline.py has saved a checkpoint:

    python scripts/realtime.py

Everything so far scored recordings in one batched pass. A deployed iBCI
decoder sees one 20 ms bin at a time and must answer before the next one
arrives. This phase is that loop: RealtimeDecoder wraps the frozen Phase 3
GRU and the Phase 5 drift monitor behind a single step(bin) call that
returns the velocity command and the current drift score.

Two checks matter:

  1. Fidelity: streaming bin-by-bin must produce the same predictions as the
     batched pass (the GRU is stateful, so this verifies the hidden state is
     carried correctly). Verified here to float32 tolerance on real data,
     and the per-session R2 of the streamed predictions is reported.
  2. Latency: per-step wall time against the 20 ms bin budget, measured over
     a full held-out recording after a warmup.
"""
import argparse
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import r2_score

from drift_monitor import DriftMonitor
from gru_baseline import TorchDecoder, load_decoder
from ridge_baseline import load_split, mean_r2, scored_rows, session_index


class RealtimeDecoder:
    """One 20 ms spike bin in, one velocity command and drift score out."""

    def __init__(self, decoder: TorchDecoder, monitor: DriftMonitor):
        self.decoder = decoder
        self.monitor = monitor
        self.hidden = None
        decoder.model.eval()

    def reset(self) -> None:
        """Start of a new recording: clear GRU state and monitor state."""
        self.hidden = None
        self.monitor.reset()

    def step(self, spike_bin: np.ndarray) -> tuple[np.ndarray, float]:
        score = self.monitor.update(spike_bin.astype(np.float64))
        x = (spike_bin.astype(np.float32) - self.decoder.mean) / self.decoder.std
        with torch.no_grad():
            out, self.hidden = self.decoder.model(
                torch.from_numpy(x).view(1, 1, -1), self.hidden
            )
        velocity = out.view(-1).numpy() * self.decoder.y_scale
        return velocity, score

    def run(self, spikes: np.ndarray) -> np.ndarray:
        """Stream a whole recording; returns the (T, 7) predictions."""
        self.reset()
        return np.stack([self.step(b)[0] for b in spikes])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--data-dir", type=Path, default=Path("data/000954"))
    parser.add_argument("--checkpoint", type=Path, default=Path("runs/gru_baseline.pt"))
    parser.add_argument("--halflife", type=int, default=500)
    parser.add_argument("--threads", type=int, default=1,
                        help="torch threads; 1 mimics a core pinned to the control loop")
    args = parser.parse_args()

    torch.set_num_threads(args.threads)
    if not args.checkpoint.exists():
        raise SystemExit(f"No checkpoint at {args.checkpoint}. Run scripts/gru_baseline.py first.")
    decoder = load_decoder(args.checkpoint)
    monitor = DriftMonitor(decoder.mean, decoder.std, args.halflife)
    rt = RealtimeDecoder(decoder, monitor)

    held_out = load_split(args.data_dir, "held-out-calib")
    if not held_out:
        raise SystemExit(f"Missing .nwb files under {args.data_dir}. Run scripts/download_h1.sh first.")

    # 1. Fidelity: streamed == batched, on every held-out recording.
    worst = 0.0
    streamed_by_rec = {}
    for rec in held_out:
        streamed = rt.run(rec.spikes)
        batched = decoder.predict(rec.spikes)
        worst = max(worst, float(np.abs(streamed - batched).max()))
        streamed_by_rec[rec.name] = streamed
    print(f"fidelity: max |streamed - batched| over {len(held_out)} recordings = {worst:.2e}")

    print("streamed zero-shot R2 per session:")
    per_session = {}
    for rec in held_out:
        per_session.setdefault(rec.session, []).append(rec)
    session_r2 = {}
    for session in sorted(per_session, key=session_index):
        truth, pred = [], []
        for rec in per_session[session]:
            rows = scored_rows(rec)
            truth.append(rec.kin[rows])
            pred.append(streamed_by_rec[rec.name][rows])
        session_r2[session] = r2_score(
            np.concatenate(truth), np.concatenate(pred), multioutput="variance_weighted"
        )
        print(f"  {session:<4} {session_r2[session]:6.3f}")
    print(f"  mean {mean_r2(session_r2):6.3f}  (Phase 3 batched: 0.206)\n")

    # 2. Latency: per-step wall time on one full recording, after warmup.
    rec = held_out[0]
    rt.reset()
    for b in rec.spikes[:100]:
        rt.step(b)
    rt.reset()
    times = np.empty(len(rec.spikes))
    for i, b in enumerate(rec.spikes):
        start = time.perf_counter()
        rt.step(b)
        times[i] = time.perf_counter() - start
    times_ms = times * 1e3
    print(f"latency over {len(times)} bins ({args.threads} torch thread(s)):")
    print(f"  mean {times_ms.mean():.3f} ms   p50 {np.percentile(times_ms, 50):.3f} ms   "
          f"p99 {np.percentile(times_ms, 99):.3f} ms   max {times_ms.max():.3f} ms")
    print(f"  budget 20 ms per bin: p99 uses {np.percentile(times_ms, 99) / 20:.1%} of it")


if __name__ == "__main__":
    main()
