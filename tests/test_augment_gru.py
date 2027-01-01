"""Tests for scripts/augment_gru.py. All data is synthetic, so no download is needed."""
import numpy as np
import pytest
import torch

from augment_gru import DriftAugment

N_CHANNELS = 16
BATCH, BINS = 8, 30


@pytest.fixture
def rng():
    return np.random.default_rng(0)


@pytest.fixture
def stats():
    mean = np.full(N_CHANNELS, 4.0, np.float32)
    std = np.full(N_CHANNELS, 2.0, np.float32)
    return mean, std


def test_zero_strength_with_no_drop_is_identity(rng, stats):
    aug = DriftAugment(gain=0.0, offset=0.0, drop=0.0, mean=stats[0], std=stats[1])
    x = torch.randn(BATCH, BINS, N_CHANNELS)
    torch.testing.assert_close(aug(x, rng), x)


def test_corruption_is_constant_over_time_within_a_chunk(rng, stats):
    aug = DriftAugment(gain=0.2, offset=0.3, drop=0.0, mean=stats[0], std=stats[1])
    x = torch.ones(BATCH, BINS, N_CHANNELS)
    out = aug(x, rng)
    # Constant input + time-constant gain/offset -> constant output over time.
    torch.testing.assert_close(out.std(dim=1), torch.zeros(BATCH, N_CHANNELS))
    # But it varies across samples and channels (that's the point).
    assert out[:, 0, :].std() > 0.1


def test_offset_statistics_match_sigma(rng, stats):
    aug = DriftAugment(gain=0.0, offset=0.3, drop=0.0, mean=stats[0], std=stats[1])
    x = torch.zeros(500, 1, N_CHANNELS)
    out = aug(x, rng)
    assert out.mean().abs() < 0.02
    assert out.std() == pytest.approx(0.3, abs=0.02)


def test_dropped_channels_take_the_silent_value(rng, stats):
    mean, std = stats
    aug = DriftAugment(gain=0.0, offset=0.0, drop=1.0, mean=mean, std=std)  # drop everything
    x = torch.randn(BATCH, BINS, N_CHANNELS)
    out = aug(x, rng)
    silent = torch.from_numpy(-mean / std)
    torch.testing.assert_close(out, silent.expand_as(out))


def test_drop_rate_is_respected(rng, stats):
    aug = DriftAugment(gain=0.0, offset=0.0, drop=0.25, mean=stats[0], std=stats[1])
    x = torch.ones(1000, 2, N_CHANNELS)
    out = aug(x, rng)
    silent = (-stats[0] / stats[1])[0]
    dropped = (out[:, 0, :] == silent).float().mean().item()
    assert dropped == pytest.approx(0.25, abs=0.03)


def test_augmentation_leaves_the_input_tensor_untouched(rng, stats):
    aug = DriftAugment(gain=0.2, offset=0.3, drop=0.1, mean=stats[0], std=stats[1])
    x = torch.randn(BATCH, BINS, N_CHANNELS)
    before = x.clone()
    aug(x, rng)
    torch.testing.assert_close(x, before)
