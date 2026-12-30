#!/usr/bin/env bash
# Download FALCON H1 (DANDI 000954, ~100 MB) into data/000954/.
# Run from the repo root:  bash scripts/download_h1.sh
set -euo pipefail

mkdir -p data
cd data
dandi download https://dandiarchive.org/dandiset/000954/draft
echo
echo "Downloaded splits:"
ls -d 000954/sub-*
