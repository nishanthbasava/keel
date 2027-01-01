"""Inference API wrapping DeployedDecoder (Phase 13).

Offline scoring service: load a read-in checkpoint, POST the day's morning
calibration block once, then POST spike bins to decode. One decoder instance
per process -- the GRU hidden state and monitor are per-stream, so this
serves ONE signal stream; scale by running one replica per stream, never by
adding replicas behind one Service. The real-time control loop itself should
run co-located with the signal source (see REPORT.md, Phase 13); this API is
for offline scoring and integration tests.

Run locally:

    pip install -r requirements-serve.txt
    KEEL_CHECKPOINT=runs/seed_sweep/readin_s0.pt \
        .venv/bin/uvicorn --app-dir scripts serve:app --port 8000

Endpoints:

    GET  /health     liveness + whether the day is calibrated
    POST /calibrate  {"spikes": [[...], ...]} morning block -> restats + alarm
    POST /decode     {"spikes": [[...], ...]} -> velocities, drift scores,
                     alarms; hidden state carries across calls
    POST /reset      clear stream state (new recording, same day stats)
"""
import os
import threading
from pathlib import Path

import numpy as np
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from deploy_realtime import DeployedDecoder


class Spikes(BaseModel):
    spikes: list[list[float]]


def create_app(checkpoint: Path, ema_halflife: int | None = None) -> FastAPI:
    app = FastAPI(title="keel decoder")
    decoder = DeployedDecoder(checkpoint, ema_halflife=ema_halflife)
    n_channels = len(decoder.train_mean)
    lock = threading.Lock()  # step() is stateful; one request at a time
    state = {"calibrated": False}

    def as_array(payload: Spikes) -> np.ndarray:
        x = np.asarray(payload.spikes, dtype=np.float64)
        if x.ndim != 2 or x.shape[1] != n_channels:
            raise HTTPException(
                status_code=422,
                detail=f"spikes must be (bins, {n_channels}); got {list(x.shape)}",
            )
        return x

    @app.get("/health")
    def health():
        return {
            "status": "ok",
            "checkpoint": str(checkpoint),
            "n_channels": n_channels,
            "calibrated": state["calibrated"],
        }

    @app.post("/calibrate")
    def calibrate(payload: Spikes):
        x = as_array(payload)
        with lock:
            decoder.calibrate(x)
            state["calibrated"] = True
            return {"n_bins": len(x), "alarm_threshold": decoder.threshold}

    @app.post("/decode")
    def decode(payload: Spikes):
        if not state["calibrated"]:
            raise HTTPException(status_code=409, detail="POST /calibrate first")
        x = as_array(payload)
        with lock:
            velocities, scores, alarms = [], [], []
            for spike_bin in x:
                velocity, score, alarmed = decoder.step(spike_bin)
                velocities.append(velocity.tolist())
                scores.append(score)
                alarms.append(bool(alarmed))
        return {"velocities": velocities, "drift_scores": scores, "alarms": alarms}

    @app.post("/reset")
    def reset():
        if not state["calibrated"]:
            raise HTTPException(status_code=409, detail="POST /calibrate first")
        with lock:
            decoder.reset()
        return {"status": "reset"}

    return app


# uvicorn entry point: configuration via environment, k8s-style.
if os.environ.get("KEEL_CHECKPOINT"):
    app = create_app(
        Path(os.environ["KEEL_CHECKPOINT"]),
        int(os.environ["KEEL_EMA_HALFLIFE"]) if os.environ.get("KEEL_EMA_HALFLIFE") else None,
    )
