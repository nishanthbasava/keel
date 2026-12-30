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
