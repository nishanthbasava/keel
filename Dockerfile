# Experiment image for keel: runs any scripts/*.py entry point.
# Build:  docker build -t keel .
# Run:    docker run -v <data>:/app/data -v <results>:/results keel scripts/gru_baseline.py --seed 1
FROM python:3.12-slim

WORKDIR /app

# CPU-only torch first, so falcon-challenge does not pull the multi-GB CUDA build.
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY scripts/ scripts/

# Scripts import each other as top-level modules (same as pytest's pythonpath).
ENV PYTHONPATH=/app/scripts
ENTRYPOINT ["python"]
