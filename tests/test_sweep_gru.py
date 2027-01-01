"""Tests for scripts/sweep_gru.py. All data is synthetic, so no download is needed."""
import numpy as np
import pytest
import torch

from gru_baseline import GRUDecoder
from ridge_baseline import Recording
from sweep_gru import smooth_spikes, transform_recordings

N_CHANNELS = 6


@pytest.fixture
def rng():
    return np.random.default_rng(0)


# --- smoothing ----------------------------------------------------------------


def test_smooth_zero_halflife_is_identity(rng):
    spikes = rng.poisson(2.0, size=(50, N_CHANNELS))
    np.testing.assert_array_equal(smooth_spikes(spikes, 0), spikes.astype(np.float32))


def test_smooth_impulse_decays_by_half_per_halflife():
    spikes = np.zeros((33, 1))
    spikes[0, 0] = 1.0
    smoothed = smooth_spikes(spikes, halflife_bins=8)
    alpha = smoothed[0, 0]
    # Geometric decay: after 8 more bins the response has halved.
    assert smoothed[8, 0] == pytest.approx(alpha / 2, rel=1e-5)
    assert smoothed[16, 0] == pytest.approx(alpha / 4, rel=1e-5)


def test_smooth_is_causal(rng):
    spikes = rng.poisson(2.0, size=(100, N_CHANNELS)).astype(np.float64)
    changed = spikes.copy()
    changed[60:] += 10
    a = smooth_spikes(spikes, 4)
    b = smooth_spikes(changed, 4)
    np.testing.assert_array_equal(a[:60], b[:60])
    assert (b[60:] > a[60:]).all()


def test_smooth_preserves_a_constant_rate():
    spikes = np.full((400, N_CHANNELS), 3.0)
    smoothed = smooth_spikes(spikes, 8)
    # EMA of a constant converges to the constant (no gain or loss).
    np.testing.assert_allclose(smoothed[-1], 3.0, rtol=1e-5)


# --- transform_recordings -------------------------------------------------------


def test_transform_applies_sqrt_then_smooth(rng):
    spikes = rng.poisson(4.0, size=(80, N_CHANNELS)).astype(np.uint8)
    kin = rng.normal(size=(80, 7)).astype(np.float32)
    rec = Recording("S0_set_1", "S0", spikes, kin, np.ones(80, dtype=bool))

    (out,) = transform_recordings([rec], smooth=4, use_sqrt=True)
    expected = smooth_spikes(np.sqrt(spikes.astype(np.float32)), 4)
    np.testing.assert_allclose(out.spikes, expected)
    assert out.kin is rec.kin and out.eval_mask is rec.eval_mask


def test_transform_noop_returns_the_same_objects(rng):
    rec = Recording(
        "S0_set_1", "S0", rng.poisson(2.0, size=(50, N_CHANNELS)),
        rng.normal(size=(50, 7)), np.ones(50, dtype=bool),
    )
    assert transform_recordings([rec], smooth=0, use_sqrt=False)[0] is rec


# --- GRUDecoder layers ----------------------------------------------------------


def test_gru_decoder_supports_two_layers(rng):
    torch.manual_seed(0)
    model = GRUDecoder(N_CHANNELS, 7, hidden=16, dropout=0.0, layers=2)
    x = torch.randn(1, 30, N_CHANNELS)
    out, h = model(x)
    assert out.shape == (1, 30, 7)
    assert h.shape == (2, 1, 16)  # one hidden state per layer
