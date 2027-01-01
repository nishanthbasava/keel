# keel

Cross-session neural decoding on the [FALCON benchmark](https://snel-repo.github.io/falcon/),
with a drift monitor and a real-time inference path.

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
bash scripts/download_h1.sh      # FALCON H1, ~100 MB, into data/000954/
python scripts/inspect_h1.py     # print shapes, firing rates, first look at drift
```

## Scripts

Results and protocol details for each are logged in [REPORT.md](REPORT.md).

```bash
python scripts/ridge_baseline.py   # phase 1: ridge / Wiener filter baseline
python scripts/fewshot_ridge.py    # phase 2: few-shot ridge on held-out days
python scripts/gru_baseline.py     # phase 3: GRU baseline (saves runs/gru_baseline.pt)
python scripts/readin_gru.py       # phase 4: GRU with per-session read-in layers
python scripts/drift_monitor.py    # phase 5: online drift monitor
python scripts/realtime.py         # phase 6: streaming decoder + monitor, latency check
python scripts/strategy_select.py  # phase 7: pick each day's adaptation on its calib tail
python scripts/sweep_gru.py        # phase 8: input smoothing / capacity sweep
python scripts/augment_gru.py      # phase 10: drift augmentation (gain/offset/dropout jitter)
```
