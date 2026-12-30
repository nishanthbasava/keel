"""Phase 0: load FALCON H1 and print what the data looks like.

Run from the repo root after scripts/download_h1.sh:

    python scripts/inspect_h1.py

For every .nwb file this prints the array shapes and a few sanity numbers,
then compares per-channel firing rates across sessions as a first look at drift.
"""
import argparse
import re
from collections import defaultdict
from pathlib import Path

import numpy as np
from falcon_challenge.config import H1_NEW_TO_OLD, FalconConfig, FalconTask
from falcon_challenge.dataloaders import load_nwb

BIN_S = 0.02  # FALCON bins spikes at 20 ms


def recording_name(fn: Path) -> str:
    """Map a file to its recording, e.g. 'S0_set_1' (session 0, first block of that day).

    H1 file names carry an anonymized timestamp (ses-19250101T111740) that the
    codepack maps to a session/set label. Fall back to the file name if unknown.
    """
    match = re.search(r"ses-(\d{8}T\d{6})", fn.name)
    if match and match.group(1) in H1_NEW_TO_OLD:
        return H1_NEW_TO_OLD[match.group(1)]
    return fn.stem


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=Path("data/000954"))
    args = parser.parse_args()

    files = sorted(args.data_dir.glob("sub-*/*.nwb"))
    if not files:
        raise SystemExit(
            f"No .nwb files under {args.data_dir}. Run scripts/download_h1.sh first."
        )

    cfg = FalconConfig(task=FalconTask.h1)
    print(f"Expecting {cfg.n_channels} channels in, {cfg.out_dim} velocity dims out\n")

    # split name -> session (day) -> list of per-file (channel rates in Hz, number of bins)
    rates = defaultdict(lambda: defaultdict(list))

    for fn in files:
        split = fn.parent.name.replace("sub-HumanPitt-", "")
        recording = recording_name(fn)
        session = recording.split("_set_")[0]  # 'S0_set_1' -> 'S0'

        # spikes: (time bins, channels) spike counts per 20 ms bin
        # kin:    (time bins, 7) velocity labels
        # trial_change: (time bins,) True on the first bin of a new trial
        # eval_mask:    (time bins,) True where the benchmark scores predictions
        spikes, kin, trial_change, eval_mask = load_nwb(fn, cfg.task)

        n_bins, n_channels = spikes.shape
        channel_hz = spikes.mean(axis=0) / BIN_S
        rates[split][session].append((channel_hz, n_bins))

        print(f"[{split}] {recording}  ({fn.name})")
        print(f"  spikes {spikes.shape} {spikes.dtype}   kin {kin.shape} {kin.dtype}")
        print(f"  duration        {n_bins * BIN_S / 60:.1f} min, {int(trial_change.sum()) + 1} trials")
        print(f"  firing rate     mean {channel_hz.mean():.1f} Hz, max channel {channel_hz.max():.1f} Hz")
        print(f"  silent channels {(channel_hz == 0).sum()} of {n_channels}")
        print(f"  eval mask       {eval_mask.mean():.0%} of bins scored")
        print(f"  kin std per dim {np.round(np.nanstd(kin, axis=0), 3)}\n")

    # First look at drift: how far each session's per-channel firing rates sit
    # from the first held-in session. Bigger numbers on later sessions = drift.
    session_rates = {}
    for split in sorted(rates):
        for session, parts in rates[split].items():
            weights = np.array([n for _, n in parts], dtype=float)
            stacked = np.stack([r for r, _ in parts])
            session_rates[(split, session)] = np.average(stacked, axis=0, weights=weights)

    held_in = [key for key in session_rates if "held-in" in key[0]]
    if held_in:
        ref_key = held_in[0]
        ref = session_rates[ref_key]
        print(f"Per-channel firing rate vs. reference session {ref_key[1]}:")
        for key, r in session_rates.items():
            mean_abs_diff = np.abs(r - ref).mean()
            corr = np.corrcoef(r, ref)[0, 1]
            print(f"  [{key[0]}] {key[1]:<12} mean |diff| {mean_abs_diff:5.2f} Hz   corr {corr:.3f}")


if __name__ == "__main__":
    main()
