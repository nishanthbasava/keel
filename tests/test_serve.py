"""Tests for scripts/serve.py. Skipped when serving deps are not installed
(CI installs requirements-dev.txt only; run `pip install -r
requirements-serve.txt` to enable these)."""
import numpy as np
import pytest
import torch

fastapi = pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

from readin_gru import ReadInGRU  # noqa: E402
from serve import create_app  # noqa: E402

N_CHANNELS = 8
N_OUT = 7


@pytest.fixture
def checkpoint(tmp_path):
    torch.manual_seed(0)
    model = ReadInGRU(N_CHANNELS, N_OUT, hidden=16, dropout=0.2, sessions=["S0", "S1"])
    path = tmp_path / "readin.pt"
    torch.save(
        {
            "state_dict": model.state_dict(),
            "mean": np.full(N_CHANNELS, 4.0, np.float32),
            "std": np.full(N_CHANNELS, 2.0, np.float32),
            "y_scale": 2.0,
            "sessions": ["S0", "S1"],
            "args": {"hidden": 16, "dropout": 0.2},
        },
        path,
    )
    return path


@pytest.fixture
def client(checkpoint):
    return TestClient(create_app(checkpoint))


def spikes(rng, n_bins):
    return rng.poisson(4.0, (n_bins, N_CHANNELS)).tolist()


def test_health_reports_uncalibrated_then_calibrated(client):
    rng = np.random.default_rng(0)
    assert client.get("/health").json()["calibrated"] is False

    r = client.post("/calibrate", json={"spikes": spikes(rng, 300)})
    assert r.status_code == 200
    assert r.json()["alarm_threshold"] > 0
    assert client.get("/health").json()["calibrated"] is True


def test_decode_requires_calibration(client):
    rng = np.random.default_rng(0)
    r = client.post("/decode", json={"spikes": spikes(rng, 10)})
    assert r.status_code == 409


def test_decode_returns_velocities_scores_and_alarms(client):
    rng = np.random.default_rng(0)
    client.post("/calibrate", json={"spikes": spikes(rng, 300)})
    r = client.post("/decode", json={"spikes": spikes(rng, 50)})
    assert r.status_code == 200
    body = r.json()
    assert np.asarray(body["velocities"]).shape == (50, N_OUT)
    assert len(body["drift_scores"]) == 50
    assert len(body["alarms"]) == 50


def test_hidden_state_carries_across_decode_calls(client):
    rng = np.random.default_rng(0)
    client.post("/calibrate", json={"spikes": spikes(rng, 300)})
    stream = spikes(rng, 80)

    a = client.post("/decode", json={"spikes": stream[:40]}).json()["velocities"]
    b = client.post("/decode", json={"spikes": stream[40:]}).json()["velocities"]

    client.post("/reset")
    whole = client.post("/decode", json={"spikes": stream}).json()["velocities"]
    np.testing.assert_allclose(a + b, whole, atol=1e-5)


def test_wrong_channel_count_is_rejected(client):
    rng = np.random.default_rng(0)
    client.post("/calibrate", json={"spikes": spikes(rng, 300)})
    bad = rng.poisson(4.0, (10, N_CHANNELS + 1)).tolist()
    assert client.post("/decode", json={"spikes": bad}).status_code == 422
