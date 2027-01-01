"""Phase 7: per-day strategy selection on the calibration tail.

Run from the repo root after scripts/readin_gru.py has saved a checkpoint:

    python scripts/strategy_select.py

Phases 2 and 4 produced four few-shot strategies, and no single one wins
everywhere: restats takes S6 (0.451) but implodes on S11 (-0.482); the
trained read-in wins late days but sometimes cannot beat its own init. The
calibration tail (the last ~10 s of each day's calibration recording)
already exists for early stopping -- this phase uses it to pick the
strategy, per day.

Candidates, all fit on the calibration head only (the tail stays pure
validation; the winner is refit on the full recording where its Phase 2/4
protocol does so):

  ridge-recenter   Phase 1 ridge weights, bias refit from the day's means
  zs-mean          read-in GRU, mean read-in, shared stats (no adaptation)
  restats          mean read-in, day's z-scoring stats
  read-in          fresh read-in trained on the head, backbone frozen

The selected strategy's score on the day's second recording is the result.
An oracle (best eval score per day, unknowable in deployment) bounds how
much selection could ever give.

Caveat: read-in's tail score is a maximum over training epochs while the
others are single-shot, so selection is mildly biased toward read-in on
noisy tails.
"""
import argparse
from collections import defaultdict
from pathlib import Path

import torch

from fewshot_ridge import calibration_r2, recenter, split_recording
from gru_baseline import channel_stats, make_chunks
from readin_gru import SessionDecoder, adapt_readin, load_readin
from results import add_results_args, emit_results
from ridge_baseline import (
    ALPHAS,
    WienerFilter,
    exclude_minival_bins,
    load_split,
    mean_r2,
    r2_by_session,
    session_index,
)
from sweep_gru import transform_recordings


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--data-dir", type=Path, default=Path("data/000954"))
    parser.add_argument("--checkpoint", type=Path, default=Path("runs/readin_gru.pt"))
    parser.add_argument("--n-lags", type=int, default=20)
    parser.add_argument("--val-frac", type=float, default=0.2)
    parser.add_argument("--chunk-len", type=int, default=256)
    parser.add_argument("--adapt-lr", type=float, default=1e-3)
    parser.add_argument("--adapt-epochs", type=int, default=100)
    parser.add_argument("--adapt-patience", type=int, default=10)
    add_results_args(parser)
    args = parser.parse_args()

    if not args.checkpoint.exists():
        raise SystemExit(f"No checkpoint at {args.checkpoint}. Run scripts/readin_gru.py first.")
    train = load_split(args.data_dir, "held-in-calib")
    val = load_split(args.data_dir, "held-in-minival")
    held_out = load_split(args.data_dir, "held-out-calib")
    if not (train and val and held_out):
        raise SystemExit(f"Missing .nwb files under {args.data_dir}. Run scripts/download_h1.sh first.")
    exclude_minival_bins(train, val)

    # Phase 1 ridge base for the ridge-recenter candidate.
    base = WienerFilter(args.n_lags).fit(train)
    minival = {alpha: mean_r2(r2_by_session(base.solve(alpha), val)) for alpha in ALPHAS}
    base.solve(max(minival, key=minival.get))

    # Phase 4 read-in model, backbone frozen for adaptation. GRU candidates see
    # the checkpoint's input transform; the ridge candidate stays on raw counts.
    model, mean, std, y_scale = load_readin(args.checkpoint)
    model.freeze_backbone()
    device = "cpu"
    tf = torch.load(args.checkpoint, map_location="cpu", weights_only=False).get(
        "transform", {"smooth": 0, "sqrt": False}
    )
    print(f"checkpoint transform: {tf}")
    held_out_tf = transform_recordings(held_out, tf["smooth"], tf["sqrt"])

    by_session = defaultdict(list)
    for rec in held_out:
        by_session[rec.session].append(rec)
    by_session_tf = defaultdict(list)
    for rec in held_out_tf:
        by_session_tf[rec.session].append(rec)

    tail_scores = defaultdict(dict)  # candidate -> session -> tail R2
    eval_scores = defaultdict(dict)  # candidate -> session -> eval R2
    selected, oracle = {}, {}
    for session in sorted(by_session, key=session_index):
        calib, *evals = by_session[session]
        if not evals:
            print(f"{session}: only one recording, skipping")
            continue
        head, tail = split_recording(calib, 1 - args.val_frac)
        calib_tf, *evals_tf = by_session_tf[session]
        head_tf, tail_tf = split_recording(calib_tf, 1 - args.val_frac)

        # ridge-recenter: bias from the head for the tail, from full calib for eval
        tail_scores["ridge-recenter"][session] = calibration_r2(recenter(base, [head]), tail)
        eval_scores["ridge-recenter"][session] = mean_r2(
            r2_by_session(recenter(base, [calib]), evals)
        )

        # zs-mean: nothing is fit, tail and eval use the same frozen decoder
        model.add_session(session, model.mean_readin().to(device))
        decoder = SessionDecoder(model, session, mean, std, y_scale, device)
        tail_scores["zs-mean"][session] = mean_r2(r2_by_session(decoder, [tail_tf]))
        eval_scores["zs-mean"][session] = mean_r2(r2_by_session(decoder, evals_tf))

        # restats: day stats from the head for the tail, from full calib for eval
        head_mean, head_std = channel_stats([head_tf])
        head_decoder = SessionDecoder(model, session, head_mean, head_std, y_scale, device)
        tail_scores["restats"][session] = mean_r2(r2_by_session(head_decoder, [tail_tf]))
        day_mean, day_std = channel_stats([calib_tf])
        day_decoder = SessionDecoder(model, session, day_mean, day_std, y_scale, device)
        eval_scores["restats"][session] = mean_r2(r2_by_session(day_decoder, evals_tf))

        # read-in: train on the head, early stop on the tail (Phase 4 protocol)
        head_chunks = make_chunks([head_tf], mean, std, y_scale, args.chunk_len)

        def tail_fn(decoder=decoder, tail_tf=tail_tf):
            return mean_r2(r2_by_session(decoder, [tail_tf]))

        tail_scores["read-in"][session] = adapt_readin(
            model, session, head_chunks, tail_fn,
            args.adapt_lr, args.adapt_epochs, args.adapt_patience, device,
        )
        eval_scores["read-in"][session] = mean_r2(r2_by_session(decoder, evals_tf))

        winner = max(tail_scores, key=lambda c: tail_scores[c][session])
        selected[session] = eval_scores[winner][session]
        oracle[session] = max(eval_scores[c][session] for c in eval_scores)
        print(
            f"{session}: tails "
            + " ".join(f"{c} {tail_scores[c][session]:.3f}" for c in tail_scores)
            + f"   -> {winner} (eval {selected[session]:.3f}, oracle {oracle[session]:.3f})"
        )

    candidates = list(eval_scores)
    print(f"\n{'session':<9}" + "".join(f"{c:>15}" for c in candidates) + f"{'selected':>10}{'oracle':>8}")
    for session in sorted(selected, key=session_index):
        row = "".join(f"{eval_scores[c][session]:15.3f}" for c in candidates)
        print(f"{session:<9}{row}{selected[session]:10.3f}{oracle[session]:8.3f}")
    means = "".join(f"{mean_r2(eval_scores[c]):15.3f}" for c in candidates)
    print(f"{'mean':<9}{means}{mean_r2(selected):10.3f}{mean_r2(oracle):8.3f}")

    emit_results(args, "strategy_select", {
        "tail": {c: dict(tail_scores[c]) for c in candidates},
        "eval": {c: dict(eval_scores[c], mean=mean_r2(eval_scores[c])) for c in candidates},
        "selected": dict(selected, mean=mean_r2(selected)),
        "oracle": dict(oracle, mean=mean_r2(oracle)),
    })


if __name__ == "__main__":
    main()
