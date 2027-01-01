"""Phase 3: GRU baseline on FALCON H1.

Run from the repo root after scripts/download_h1.sh:

    python scripts/gru_baseline.py

A single-layer GRU over z-scored spike counts with a linear velocity readout,
trained on held-in-calib with a masked MSE on the scored bins. Causal and
stateful: at eval time a recording streams through in one pass, bin by bin,
which is the same path a real-time decoder would use. Early stopping picks the
epoch with the best held-in minival R2 (the FALCON metric); held-out days are
scored zero-shot with the frozen result, as in Phase 1.

Labels are divided by one global std so the loss is well-scaled without
changing the relative weight of the 7 dims, which keeps the training objective
aligned with the variance-weighted metric.
"""
import argparse
import copy
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn.utils.rnn import pad_sequence

from results import add_results_args, emit_results
from ridge_baseline import (
    Recording,
    exclude_minival_bins,
    load_split,
    mean_r2,
    r2_by_session,
    scored_rows,
)


def channel_stats(recordings: list[Recording]) -> tuple[np.ndarray, np.ndarray]:
    """Per-channel mean and std of spike counts; silent channels get std 1."""
    spikes = np.concatenate([rec.spikes for rec in recordings]).astype(np.float64)
    mean, std = spikes.mean(axis=0), spikes.std(axis=0)
    std[std < 1e-6] = 1.0
    return mean.astype(np.float32), std.astype(np.float32)


def label_scale(recordings: list[Recording]) -> float:
    """One global std across dims, so scaling does not reweight the metric."""
    kin = np.concatenate([rec.kin[scored_rows(rec)] for rec in recordings])
    return float(np.sqrt(kin.var(axis=0).mean()))


class GRUDecoder(nn.Module):
    """Spike counts in, velocities out, one bin at a time."""

    def __init__(self, n_channels: int, n_out: int, hidden: int, dropout: float, layers: int = 1):
        super().__init__()
        self.gru = nn.GRU(n_channels, hidden, num_layers=layers, batch_first=True)
        self.drop = nn.Dropout(dropout)
        self.readout = nn.Linear(hidden, n_out)

    def forward(self, x: torch.Tensor, h: torch.Tensor | None = None):
        out, h = self.gru(x, h)
        return self.readout(self.drop(out)), h


class TorchDecoder:
    """Adapter with the WienerFilter predict() interface, so r2_by_session
    scores the GRU with exactly the same code as the ridge baselines."""

    def __init__(self, model: GRUDecoder, mean, std, y_scale: float, device: str):
        self.model, self.mean, self.std, self.y_scale, self.device = model, mean, std, y_scale, device

    def predict(self, spikes: np.ndarray) -> np.ndarray:
        x = torch.from_numpy((spikes.astype(np.float32) - self.mean) / self.std)
        self.model.eval()
        with torch.no_grad():
            out, _ = self.model(x.unsqueeze(0).to(self.device))
        return out.squeeze(0).cpu().numpy() * self.y_scale


def load_decoder(path: Path, device: str = "cpu") -> TorchDecoder:
    """Rebuild a TorchDecoder from a checkpoint saved by main()."""
    ckpt = torch.load(path, map_location=device, weights_only=False)
    saved = ckpt["args"]
    n_channels = len(ckpt["mean"])
    n_out = ckpt["state_dict"]["readout.bias"].shape[0]
    model = GRUDecoder(
        n_channels, n_out, saved["hidden"], saved["dropout"], saved.get("layers", 1)
    ).to(device)
    model.load_state_dict(ckpt["state_dict"])
    return TorchDecoder(model, ckpt["mean"], ckpt["std"], ckpt["y_scale"], device)


def window_starts(n_bins: int, chunk_len: int) -> list[int]:
    """Starts of chunk_len windows covering every bin (the last may overlap)."""
    if n_bins <= chunk_len:
        return [0]
    starts = list(range(0, n_bins - chunk_len + 1, chunk_len))
    if starts[-1] + chunk_len < n_bins:
        starts.append(n_bins - chunk_len)
    return starts


def make_chunks(recordings, mean, std, y_scale, chunk_len):
    """Fixed-length (x, y, mask) training windows; windows with no scored bin are dropped."""
    chunks = []
    for rec in recordings:
        x = torch.from_numpy((rec.spikes.astype(np.float32) - mean) / std)
        y = torch.from_numpy(np.nan_to_num(rec.kin, nan=0.0).astype(np.float32) / y_scale)
        mask = torch.from_numpy(scored_rows(rec))
        for start in window_starts(len(x), chunk_len):
            sl = slice(start, start + chunk_len)
            if mask[sl].any():
                chunks.append((x[sl], y[sl], mask[sl]))
    return chunks


def masked_mse(pred: torch.Tensor, y: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """MSE over scored bins only; masked bins contribute nothing."""
    weight = mask.float().unsqueeze(-1)
    return ((pred - y) ** 2 * weight).sum() / (weight.sum() * y.shape[-1])


def train_epoch(model, chunks, optimizer, batch_size, rng, device, augment=None) -> float:
    model.train()
    order = rng.permutation(len(chunks))
    losses = []
    for i in range(0, len(order), batch_size):
        batch = [chunks[j] for j in order[i : i + batch_size]]
        x = pad_sequence([c[0] for c in batch], batch_first=True).to(device)
        if augment is not None:
            x = augment(x, rng)
        y = pad_sequence([c[1] for c in batch], batch_first=True).to(device)
        mask = pad_sequence([c[2] for c in batch], batch_first=True).to(device)
        pred, _ = model(x)
        loss = masked_mse(pred, y, mask)
        optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        losses.append(loss.item())
    return float(np.mean(losses))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--data-dir", type=Path, default=Path("data/000954"))
    parser.add_argument("--hidden", type=int, default=256)
    parser.add_argument("--dropout", type=float, default=0.2)
    parser.add_argument("--chunk-len", type=int, default=256, help="training window in 20 ms bins")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--patience", type=int, default=8, help="epochs without a new best before stopping")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cpu", help="cpu is deterministic; mps/cuda are faster")
    parser.add_argument("--out", type=Path, default=Path("runs/gru_baseline.pt"))
    add_results_args(parser)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)

    train = load_split(args.data_dir, "held-in-calib")
    val = load_split(args.data_dir, "held-in-minival")
    held_out = load_split(args.data_dir, "held-out-calib")
    if not (train and val and held_out):
        raise SystemExit(
            f"Missing .nwb files for one of the H1 splits under {args.data_dir}. "
            "Run scripts/download_h1.sh first."
        )

    excluded = exclude_minival_bins(train, val)
    print(f"excluded {excluded} minival bins from training (minival is a prefix of calib)")

    mean, std = channel_stats(train)
    y_scale = label_scale(train)
    chunks = make_chunks(train, mean, std, y_scale, args.chunk_len)
    n_channels, n_out = train[0].spikes.shape[1], train[0].kin.shape[1]
    print(f"{len(chunks)} training chunks of {args.chunk_len} bins, {n_channels} channels")

    model = GRUDecoder(n_channels, n_out, args.hidden, args.dropout).to(args.device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"GRU hidden {args.hidden}, {n_params:,} parameters, device {args.device}\n")

    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    decoder = TorchDecoder(model, mean, std, y_scale, args.device)
    best_r2, best_state, best_epoch = -np.inf, None, -1
    for epoch in range(args.epochs):
        start = time.time()
        loss = train_epoch(model, chunks, optimizer, args.batch_size, rng, args.device)
        val_r2 = mean_r2(r2_by_session(decoder, val))
        marker = ""
        if val_r2 > best_r2:
            best_r2, best_epoch = val_r2, epoch
            best_state = copy.deepcopy(model.state_dict())
            marker = "  *"
        took = time.time() - start
        print(f"epoch {epoch:3d}  loss {loss:.4f}  minival R2 {val_r2:.3f}  ({took:.0f}s){marker}")
        if epoch - best_epoch >= args.patience:
            print(f"no improvement for {args.patience} epochs, stopping")
            break

    model.load_state_dict(best_state)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "state_dict": best_state,
            "mean": mean,
            "std": std,
            "y_scale": y_scale,
            "args": vars(args),
            "minival_r2": best_r2,
        },
        args.out,
    )
    print(f"\nbest epoch {best_epoch}, saved to {args.out}\n")

    results = {
        "held-in minival": r2_by_session(decoder, val),
        "held-out zero-shot": r2_by_session(decoder, held_out),
    }
    for label, scores in results.items():
        print(f"{label}: mean R2 {mean_r2(scores):.3f}")
        for session, score in scores.items():
            print(f"  {session:<4} {score:6.3f}")
        print()

    gap = mean_r2(results["held-in minival"]) - mean_r2(results["held-out zero-shot"])
    print(f"drift gap (held-in minus held-out): {gap:.3f}")

    emit_results(args, "gru_baseline", {
        "minival": results["held-in minival"],
        "minival_mean": mean_r2(results["held-in minival"]),
        "zero_shot": results["held-out zero-shot"],
        "zero_shot_mean": mean_r2(results["held-out zero-shot"]),
        "gap": gap,
        "best_epoch": best_epoch,
    })


if __name__ == "__main__":
    main()
