"""Tests for scripts/gru_baseline.py. All data is synthetic and tiny, so they run on CPU."""
import numpy as np
import pytest
import torch

from gru_baseline import (
    GRUDecoder,
    TorchDecoder,
    channel_stats,
    label_scale,
    make_chunks,
    masked_mse,
    train_epoch,
    window_starts,
)
from ridge_baseline import Recording, r2_by_session

N_CHANNELS = 8
N_OUT = 7


@pytest.fixture
def rng():
    return np.random.default_rng(0)


def make_recording(rng, name="S0_set_1", n_bins=400, silent_channel=None):
    spikes = rng.poisson(2.0, size=(n_bins, N_CHANNELS)).astype(np.uint8)
    if silent_channel is not None:
        spikes[:, silent_channel] = 0
    kin = (0.01 * spikes.astype(np.float32)[:, :N_OUT]) + 0.001 * rng.normal(
        size=(n_bins, N_OUT)
    ).astype(np.float32)
    return Recording(name, name.split("_set_")[0], spikes, kin, np.ones(n_bins, dtype=bool))


# --- normalization ------------------------------------------------------------


def test_channel_stats_give_silent_channels_std_one(rng):
    recs = [make_recording(rng, silent_channel=3)]
    mean, std = channel_stats(recs)
    assert mean[3] == 0
    assert std[3] == 1.0
    assert (std[np.arange(N_CHANNELS) != 3] > 0.5).all()


def test_label_scale_preserves_relative_dim_weighting(rng):
    rec = make_recording(rng)
    scale = label_scale([rec])
    kin = rec.kin.astype(np.float64)
    assert scale == pytest.approx(np.sqrt(kin.var(axis=0).mean()), rel=1e-5)
    # One global scalar: scaled variances keep their ratios.
    scaled_var = (kin / scale).var(axis=0)
    np.testing.assert_allclose(scaled_var / kin.var(axis=0), 1 / scale**2)


# --- chunking -----------------------------------------------------------------


def test_window_starts_cover_every_bin():
    for n_bins, chunk_len in [(1000, 256), (256, 256), (100, 256), (257, 256)]:
        starts = window_starts(n_bins, chunk_len)
        covered = np.zeros(n_bins, dtype=bool)
        for s in starts:
            assert s + chunk_len <= max(n_bins, chunk_len)  # no out-of-range reads
            covered[s : s + chunk_len] = True
        assert covered.all()


def test_make_chunks_drops_fully_masked_windows(rng):
    rec = make_recording(rng, n_bins=512)
    rec.eval_mask[256:] = False  # second window has nothing to score
    mean, std = channel_stats([rec])
    chunks = make_chunks([rec], mean, std, 1.0, chunk_len=256)
    assert len(chunks) == 1
    assert chunks[0][2].all()


def test_make_chunks_zeroes_nan_labels_and_masks_them(rng):
    rec = make_recording(rng, n_bins=256)
    rec.kin[10:20] = np.nan
    mean, std = channel_stats([rec])
    (x, y, mask) = make_chunks([rec], mean, std, 1.0, chunk_len=256)[0]
    assert torch.isfinite(y).all()
    assert not mask[10:20].any()


# --- model --------------------------------------------------------------------


def test_gru_predictions_are_causal(rng):
    torch.manual_seed(0)
    model = GRUDecoder(N_CHANNELS, N_OUT, hidden=16, dropout=0.0)
    zeros, ones = np.zeros(N_CHANNELS, np.float32), np.ones(N_CHANNELS, np.float32)
    decoder = TorchDecoder(model, zeros, ones, 1.0, "cpu")

    spikes = rng.poisson(2.0, size=(100, N_CHANNELS)).astype(np.uint8)
    changed = spikes.copy()
    cut = 60
    changed[cut:] = 0

    np.testing.assert_allclose(decoder.predict(spikes)[:cut], decoder.predict(changed)[:cut], atol=1e-6)


def test_predict_applies_normalization_and_label_scale(rng):
    torch.manual_seed(0)
    model = GRUDecoder(N_CHANNELS, N_OUT, hidden=16, dropout=0.0)
    mean = np.full(N_CHANNELS, 2.0, np.float32)
    std = np.full(N_CHANNELS, 3.0, np.float32)
    decoder = TorchDecoder(model, mean, std, y_scale=5.0, device="cpu")

    spikes = rng.poisson(2.0, size=(50, N_CHANNELS)).astype(np.uint8)
    model.eval()
    with torch.no_grad():
        x = torch.from_numpy((spikes.astype(np.float32) - mean) / std).unsqueeze(0)
        expected = model(x)[0].squeeze(0).numpy() * 5.0
    np.testing.assert_allclose(decoder.predict(spikes), expected, atol=1e-6)


# --- loss ---------------------------------------------------------------------


def test_masked_mse_ignores_masked_bins():
    pred = torch.zeros(1, 10, N_OUT)
    y = torch.zeros(1, 10, N_OUT)
    y[0, 5:] = 1e6  # huge error, all masked out
    mask = torch.ones(1, 10, dtype=torch.bool)
    mask[0, 5:] = False
    assert masked_mse(pred, y, mask).item() == 0.0

    y[0, :5] = 2.0  # scored bins: squared error 4 everywhere
    assert masked_mse(pred, y, mask).item() == pytest.approx(4.0)


# --- training -----------------------------------------------------------------


def test_training_learns_a_simple_decoder(rng):
    torch.manual_seed(0)
    train = [make_recording(rng, f"S0_set_{i}", n_bins=800) for i in (1, 2)]
    probe = make_recording(rng, "S0_set_3", n_bins=400)

    mean, std = channel_stats(train)
    y_scale = label_scale(train)
    chunks = make_chunks(train, mean, std, y_scale, chunk_len=100)
    model = GRUDecoder(N_CHANNELS, N_OUT, hidden=32, dropout=0.0)
    decoder = TorchDecoder(model, mean, std, y_scale, "cpu")
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-2)

    order_rng = np.random.default_rng(0)
    first = train_epoch(model, chunks, optimizer, 8, order_rng, "cpu")
    for _ in range(30):
        last = train_epoch(model, chunks, optimizer, 8, order_rng, "cpu")

    assert last < first
    assert r2_by_session(decoder, [probe])["S0"] > 0.8
