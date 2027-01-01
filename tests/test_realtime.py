"""Tests for scripts/realtime.py. All data is synthetic and tiny, so they run on CPU."""
import numpy as np
import pytest
import torch

from drift_monitor import DriftMonitor
from gru_baseline import GRUDecoder, TorchDecoder
from realtime import RealtimeDecoder

N_CHANNELS = 8
N_OUT = 7


@pytest.fixture
def rng():
    return np.random.default_rng(0)


@pytest.fixture
def rt():
    torch.manual_seed(0)
    model = GRUDecoder(N_CHANNELS, N_OUT, hidden=16, dropout=0.2)  # dropout must be inert in eval
    mean = np.full(N_CHANNELS, 2.0, np.float32)
    std = np.full(N_CHANNELS, 1.5, np.float32)
    decoder = TorchDecoder(model, mean, std, y_scale=3.0, device="cpu")
    monitor = DriftMonitor(mean, std, halflife_bins=50)
    return RealtimeDecoder(decoder, monitor)


def test_streaming_matches_batched(rt, rng):
    """Bin-by-bin steps must reproduce the one-pass prediction exactly:
    the GRU hidden state has to be carried correctly across steps."""
    spikes = rng.poisson(2.0, size=(300, N_CHANNELS)).astype(np.uint8)
    streamed = rt.run(spikes)
    batched = rt.decoder.predict(spikes)
    np.testing.assert_allclose(streamed, batched, atol=1e-5)


def test_step_returns_the_monitor_score(rt, rng):
    spikes = rng.poisson(2.0, size=(100, N_CHANNELS)).astype(np.uint8)
    reference = DriftMonitor(rt.monitor.mean, rt.monitor.std, rt.monitor.halflife_bins)
    expected = reference.scores(spikes)

    rt.reset()
    got = np.array([rt.step(b)[1] for b in spikes])
    np.testing.assert_allclose(got, expected)


def test_reset_makes_runs_independent(rt, rng):
    spikes = rng.poisson(2.0, size=(200, N_CHANNELS)).astype(np.uint8)
    first = rt.run(spikes)
    second = rt.run(spikes)  # run() resets; state from the first pass must not leak
    np.testing.assert_allclose(first, second)


def test_run_without_reset_would_differ(rt, rng):
    """Control for the test above: carrying state across recordings does change
    the output, so reset() is load-bearing."""
    spikes = rng.poisson(2.0, size=(200, N_CHANNELS)).astype(np.uint8)
    rt.reset()
    first = np.stack([rt.step(b)[0] for b in spikes])
    carried = np.stack([rt.step(b)[0] for b in spikes])  # no reset in between
    assert not np.allclose(first[:5], carried[:5])
