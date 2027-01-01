# keel

Cross-session neural decoding on the [FALCON benchmark](https://snel-repo.github.io/falcon/),
with a drift monitor and a real-time inference path.

## Demo

`docs/` is a static demo page: a robot-arm replay of a held-out session driven
by the real decoder (ground truth vs decode, side by side), with an
adapted-vs-frozen toggle that makes day-to-day drift visible, plus the drift
monitor and the results dashboard. All traces come from the real seed-0
checkpoint on real held-out recordings.

```bash
python scripts/export_demo.py        # regenerate docs/demo_data.json
(cd docs && python -m http.server)   # view at http://localhost:8000
```

To publish it, enable GitHub Pages for the repo (Settings → Pages → deploy
from branch, `main` / `docs/`).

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
python scripts/adaptive_restats.py # phase 12: within-day stats adaptation (ema / monitor-triggered)
python scripts/deploy_realtime.py  # phase 13: deployed recipe as one streaming object
```

Experiment scripts accept `--results-out results.json` (machine-readable copy
of the run's numbers) and `--wandb` (log the same dict to Weights & Biases).
Aggregate a directory of results with
`python scripts/collect_results.py results/*.json`.

## Sweeps on Kubernetes

The experiment scripts run unchanged in a container; `k8s/` has manifests for
multi-seed sweeps (one indexed-Job pod per seed, JSON results on a shared
volume). The real-time decode loop is not a cluster workload — it runs
co-located with the signal source; the cluster trains, sweeps, and validates.

```bash
docker build -t keel .
kubectl apply -f k8s/storage.yaml -f k8s/download-job.yaml   # data volume, once
kubectl apply -f k8s/sweep-job.yaml                          # 5-seed sweep
python scripts/collect_results.py <results-volume>/*.json    # mean +/- std
```

## Serving

`scripts/serve.py` wraps the deployed decoder (augmented backbone + restats
+ drift monitor) as an HTTP API for offline scoring: POST the morning
calibration block once, then POST spike bins to `/decode`. The decoder is
stateful, so it serves one stream — one replica per stream, never scaled
horizontally.

```bash
pip install -r requirements-serve.txt
KEEL_CHECKPOINT=runs/seed_sweep/readin_s0.pt \
    uvicorn --app-dir scripts serve:app --port 8000

# or on the cluster (after the sweep has written checkpoints):
docker build -f Dockerfile.serve -t keel-serve .
kubectl apply -f k8s/serve.yaml
```
