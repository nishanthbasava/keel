"""Phase 4: GRU with per-session read-in layers on FALCON H1.

Run from the repo root after scripts/download_h1.sh:

    python scripts/readin_gru.py

Phase 2 showed that for a linear decoder, most of what ~50 s of same-day data
buys is a bias correction. This phase learns that correction end to end for
the GRU: every session gets its own linear read-in (176 -> 176, identity
init) in front of a shared GRU and readout. Held-in training fits the six
read-ins and the backbone jointly. A new day then gets a fresh read-in
trained on its ~50 s calibration recording with the backbone frozen -- about
31k parameters per day instead of 335k.

Few-shot protocol matches Phase 2: the day's first recording is calibration
data, the second is only ever scored. The read-in trains on the first 80% of
the calibration recording and early-stops on the last 20%.

Strategies on held-out days:

  zs-mean     mean of the held-in read-ins, no adaptation (zero-shot reference)
  restats     mean read-in, but input z-scoring stats recomputed from the
              day's calibration recording (the cheap recenter analogue)
  read-in     fresh read-in trained on the day's calibration recording,
              backbone frozen
"""
import argparse
import copy
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from torch import nn

from fewshot_ridge import split_recording
from gru_baseline import (
    GRUDecoder,
    TorchDecoder,
    channel_stats,
    label_scale,
    make_chunks,
    masked_mse,
)
from results import add_results_args, emit_results
from ridge_baseline import (
    exclude_minival_bins,
    load_split,
    mean_r2,
    r2_by_session,
    session_index,
)
from sweep_gru import transform_recordings


def identity_readin(n_channels: int) -> nn.Linear:
    layer = nn.Linear(n_channels, n_channels)
    with torch.no_grad():
        layer.weight.copy_(torch.eye(n_channels))
        layer.bias.zero_()
    return layer


class ReadInGRU(nn.Module):
    """Per-session linear read-in in front of a shared GRU and readout."""

    def __init__(self, n_channels: int, n_out: int, hidden: int, dropout: float, sessions):
        super().__init__()
        self.n_channels = n_channels
        self.readins = nn.ModuleDict({s: identity_readin(n_channels) for s in sessions})
        self.backbone = GRUDecoder(n_channels, n_out, hidden, dropout)

    def forward(self, x: torch.Tensor, session: str, h: torch.Tensor | None = None):
        return self.backbone(self.readins[session](x), h)

    def mean_readin(self) -> nn.Linear:
        """Average of the trained read-ins: the best session-agnostic default."""
        layer = nn.Linear(self.n_channels, self.n_channels)
        with torch.no_grad():
            layer.weight.copy_(torch.stack([r.weight for r in self.readins.values()]).mean(0))
            layer.bias.copy_(torch.stack([r.bias for r in self.readins.values()]).mean(0))
        return layer

    def add_session(self, session: str, readin: nn.Linear) -> None:
        self.readins[session] = readin

    def freeze_backbone(self) -> None:
        for p in self.backbone.parameters():
            p.requires_grad_(False)


class SessionDecoder(TorchDecoder):
    """TorchDecoder that routes through one session's read-in."""

    def __init__(self, model: ReadInGRU, session: str, mean, std, y_scale, device):
        wrapped = _RoutedModule(model, session)
        super().__init__(wrapped, mean, std, y_scale, device)


class _RoutedModule(nn.Module):
    def __init__(self, model: ReadInGRU, session: str):
        super().__init__()
        self.model, self.session = model, session

    def forward(self, x, h=None):
        return self.model(x, self.session, h)


def load_readin(path: Path, device: str = "cpu"):
    """Rebuild a ReadInGRU and its stats from a checkpoint saved by main().

    Returns (model, mean, std, y_scale)."""
    ckpt = torch.load(path, map_location=device, weights_only=False)
    saved = ckpt["args"]
    n_channels = len(ckpt["mean"])
    n_out = ckpt["state_dict"]["backbone.readout.bias"].shape[0]
    model = ReadInGRU(
        n_channels, n_out, saved["hidden"], saved["dropout"], ckpt["sessions"]
    ).to(device)
    model.load_state_dict(ckpt["state_dict"])
    return model, ckpt["mean"], ckpt["std"], ckpt["y_scale"]


def train_multisession_epoch(model, chunks_by_session, optimizer, batch_size, rng, device, augment=None):
    """One epoch over every session's chunks; each batch stays within a session
    so it can route through that session's read-in."""
    batches = []
    for session, chunks in chunks_by_session.items():
        order = rng.permutation(len(chunks))
        for i in range(0, len(order), batch_size):
            batches.append((session, [chunks[j] for j in order[i : i + batch_size]]))
    losses = []
    for session, batch in (batches[k] for k in rng.permutation(len(batches))):
        routed = _RoutedModule(model, session)
        loss = _step(routed, batch, optimizer, device, augment, rng)
        losses.append(loss)
    return float(np.mean(losses))


def _step(module, batch, optimizer, device, augment=None, rng=None) -> float:
    from torch.nn.utils.rnn import pad_sequence

    module.train()
    x = pad_sequence([c[0] for c in batch], batch_first=True).to(device)
    if augment is not None:
        x = augment(x, rng)
    y = pad_sequence([c[1] for c in batch], batch_first=True).to(device)
    mask = pad_sequence([c[2] for c in batch], batch_first=True).to(device)
    pred, _ = module(x)
    loss = masked_mse(pred, y, mask)
    optimizer.zero_grad()
    loss.backward()
    nn.utils.clip_grad_norm_([p for p in module.parameters() if p.requires_grad], 1.0)
    optimizer.step()
    return loss.item()


def adapt_readin(model, session, head_chunks, tail_decoder_fn, lr, max_epochs, patience, device):
    """Train one new read-in on the day's calibration head, early-stopping on
    the tail. The backbone must already be frozen. The initial state is a
    candidate too: if no epoch beats it on the tail, the read-in is kept
    unadapted. Returns the best tail R2."""
    rng = np.random.default_rng(0)
    params = list(model.readins[session].parameters())
    optimizer = torch.optim.Adam(params, lr=lr)
    routed = _RoutedModule(model, session)
    best_r2 = tail_decoder_fn()
    best_state = copy.deepcopy(model.readins[session].state_dict())
    best_epoch = -1
    for epoch in range(max_epochs):
        order = rng.permutation(len(head_chunks))
        for i in range(0, len(order), 8):
            _step(routed, [head_chunks[j] for j in order[i : i + 8]], optimizer, device)
        tail_r2 = tail_decoder_fn()
        if tail_r2 > best_r2:
            best_r2, best_epoch = tail_r2, epoch
            best_state = copy.deepcopy(model.readins[session].state_dict())
        if epoch - best_epoch >= patience:
            break
    model.readins[session].load_state_dict(best_state)
    return best_r2


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--data-dir", type=Path, default=Path("data/000954"))
    parser.add_argument("--hidden", type=int, default=256)
    parser.add_argument("--dropout", type=float, default=0.2)
    parser.add_argument("--chunk-len", type=int, default=256)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--patience", type=int, default=8)
    parser.add_argument("--adapt-lr", type=float, default=1e-3)
    parser.add_argument("--adapt-epochs", type=int, default=100)
    parser.add_argument("--adapt-patience", type=int, default=10)
    parser.add_argument("--val-frac", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--smooth", type=int, default=0, help="causal EMA halflife in bins (0 = raw)")
    parser.add_argument("--sqrt", action="store_true", help="sqrt(counts) before smoothing")
    parser.add_argument("--aug-gain", type=float, default=0.0, help="drift augment gain sigma")
    parser.add_argument("--aug-offset", type=float, default=0.0, help="drift augment offset sigma (SDs)")
    parser.add_argument("--aug-drop", type=float, default=0.0, help="drift augment channel drop prob")
    parser.add_argument("--out", type=Path, default=Path("runs/readin_gru.pt"))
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
    train = transform_recordings(train, args.smooth, args.sqrt)
    val = transform_recordings(val, args.smooth, args.sqrt)
    held_out = transform_recordings(held_out, args.smooth, args.sqrt)

    mean, std = channel_stats(train)
    y_scale = label_scale(train)
    sessions = sorted({rec.session for rec in train}, key=session_index)
    chunks_by_session = {
        s: make_chunks([r for r in train if r.session == s], mean, std, y_scale, args.chunk_len)
        for s in sessions
    }
    n_channels, n_out = train[0].spikes.shape[1], train[0].kin.shape[1]
    model = ReadInGRU(n_channels, n_out, args.hidden, args.dropout, sessions).to(args.device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"sessions {sessions}, {n_params:,} parameters\n")

    def minival_r2() -> dict[str, float]:
        scores = {}
        for s in sessions:
            decoder = SessionDecoder(model, s, mean, std, y_scale, args.device)
            scores.update(r2_by_session(decoder, [r for r in val if r.session == s]))
        return scores

    # Held-in training: six read-ins and the backbone, jointly.
    augment = None
    if args.aug_gain or args.aug_offset or args.aug_drop:
        from augment_gru import DriftAugment

        augment = DriftAugment(args.aug_gain, args.aug_offset, args.aug_drop, mean, std)
        print(f"drift augmentation: gain {args.aug_gain}, offset {args.aug_offset}, drop {args.aug_drop}")
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    best_r2, best_state, best_epoch = -np.inf, None, -1
    for epoch in range(args.epochs):
        start = time.time()
        loss = train_multisession_epoch(
            model, chunks_by_session, optimizer, args.batch_size, rng, args.device, augment
        )
        val_r2 = mean_r2(minival_r2())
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
    held_in_scores = minival_r2()

    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {"state_dict": best_state, "mean": mean, "std": std, "y_scale": y_scale,
         "sessions": sessions, "args": vars(args), "minival_r2": best_r2,
         "transform": {"smooth": args.smooth, "sqrt": args.sqrt}},
        args.out,
    )
    print(f"\nbest epoch {best_epoch}, minival R2 {best_r2:.3f}, saved to {args.out}\n")

    # Held-out: adapt one read-in per day on its calibration recording.
    model.freeze_backbone()
    by_session = defaultdict(list)
    for rec in held_out:
        by_session[rec.session].append(rec)

    scores = defaultdict(dict)
    for session in sorted(by_session, key=session_index):
        calib, *evals = by_session[session]
        if not evals:
            print(f"{session}: only one recording, skipping")
            continue

        # zs-mean: session-agnostic read-in, shared stats, no adaptation
        model.add_session(session, model.mean_readin().to(args.device))
        decoder = SessionDecoder(model, session, mean, std, y_scale, args.device)
        scores["zs-mean"][session] = mean_r2(r2_by_session(decoder, evals))

        # restats: same read-in, day's z-scoring stats from the calib recording
        day_mean, day_std = channel_stats([calib])
        day_decoder = SessionDecoder(model, session, day_mean, day_std, y_scale, args.device)
        scores["restats"][session] = mean_r2(r2_by_session(day_decoder, evals))

        # read-in: train the new read-in on the calib head, early stop on tail
        head, tail = split_recording(calib, 1 - args.val_frac)
        head_chunks = make_chunks([head], mean, std, y_scale, args.chunk_len)

        def tail_fn(decoder=decoder, tail=tail):
            return mean_r2(r2_by_session(decoder, [tail]))

        tail_r2 = adapt_readin(
            model, session, head_chunks, tail_fn,
            args.adapt_lr, args.adapt_epochs, args.adapt_patience, args.device,
        )
        scores["read-in"][session] = mean_r2(r2_by_session(decoder, evals))
        print(
            f"{session}: tail R2 {tail_r2:.3f}   "
            + "   ".join(f"{k} {scores[k][session]:6.3f}" for k in scores)
        )

    strategies = list(scores)
    print(f"\nheld-in minival: mean R2 {mean_r2(held_in_scores):.3f}")
    print(f"\n{'session':<8}" + "".join(f"{s:>10}" for s in strategies))
    for session in sorted(scores[strategies[0]], key=session_index):
        print(f"{session:<8}" + "".join(f"{scores[s][session]:10.3f}" for s in strategies))
    print(f"{'mean':<8}" + "".join(f"{mean_r2(scores[s]):10.3f}" for s in strategies))

    best = max(strategies, key=lambda s: mean_r2(scores[s]))
    gap = mean_r2(held_in_scores) - mean_r2(scores[best])
    print(f"\nremaining gap to held-in minival (best strategy = {best}): {gap:.3f}")

    emit_results(args, "readin_gru", {
        "minival": held_in_scores,
        "minival_mean": mean_r2(held_in_scores),
        "strategies": {s: dict(scores[s], mean=mean_r2(scores[s])) for s in strategies},
        "best_strategy": best,
        "gap": gap,
    })


if __name__ == "__main__":
    main()
