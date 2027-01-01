"""Tests for scripts/adaptive_restats.py. All data is synthetic."""
import numpy as np
import pytest

from adaptive_restats import alarm_threshold, ema_stats, triggered_stats

N_CHANNELS = 10


@pytest.fixture
def rng():
    return np.random.default_rng(0)


def poisson_stream(rng, rate, n_bins):
    return rng.poisson(rate, size=(n_bins, N_CHANNELS))


INIT_MEAN = np.full(N_CHANNELS, 4.0)
INIT_VAR = np.full(N_CHANNELS, 4.0)
INIT_STD = np.full(N_CHANNELS, 2.0)


# --- ema_stats ----------------------------------------------------------------


def test_ema_stats_start_at_the_morning_values(rng):
    spikes = poisson_stream(rng, 4.0, 100)
    means, stds = ema_stats(spikes, INIT_MEAN, INIT_VAR, halflife_bins=50)
    np.testing.assert_allclose(means[0], INIT_MEAN)
    np.testing.assert_allclose(stds[0], np.sqrt(INIT_VAR))


def test_ema_stats_track_a_mean_shift(rng):
    spikes = np.concatenate([poisson_stream(rng, 4.0, 500), poisson_stream(rng, 8.0, 1500)])
    means, _ = ema_stats(spikes, INIT_MEAN, INIT_VAR, halflife_bins=100)
    assert means[400].mean() == pytest.approx(4.0, abs=0.3)
    # 10+ halflives after the shift, the mean has moved to the new rate.
    assert means[-1].mean() == pytest.approx(8.0, abs=0.4)


def test_ema_stats_are_causal(rng):
    spikes = poisson_stream(rng, 4.0, 300)
    changed = spikes.copy()
    changed[200:] += 30
    m1, s1 = ema_stats(spikes, INIT_MEAN, INIT_VAR, halflife_bins=50)
    m2, s2 = ema_stats(changed, INIT_MEAN, INIT_VAR, halflife_bins=50)
    # Bin 200's stats depend only on bins < 200, so they match through 200.
    np.testing.assert_allclose(m1[: 201], m2[: 201])
    np.testing.assert_allclose(s1[: 201], s2[: 201])
    assert (m2[250] > m1[250]).all()


def test_ema_stats_on_a_stationary_stream_stay_near_init(rng):
    spikes = poisson_stream(rng, 4.0, 3000)
    means, stds = ema_stats(spikes, INIT_MEAN, INIT_VAR, halflife_bins=500)
    assert np.abs(means - 4.0).max() < 1.0
    assert np.abs(stds - 2.0).max() < 0.6


# --- triggered_stats -----------------------------------------------------------


def test_triggered_never_refreshes_on_a_stationary_stream(rng):
    spikes = poisson_stream(rng, 4.0, 2000)
    means, stds, refreshes = triggered_stats(
        spikes, INIT_MEAN, INIT_STD, monitor_halflife=100, threshold=0.5, window=200
    )
    assert refreshes == 0
    np.testing.assert_allclose(means[-1], INIT_MEAN)


def test_triggered_refreshes_after_a_shift_and_adopts_new_stats(rng):
    spikes = np.concatenate([poisson_stream(rng, 4.0, 500), poisson_stream(rng, 9.0, 1500)])
    means, stds, refreshes = triggered_stats(
        spikes, INIT_MEAN, INIT_STD, monitor_halflife=100, threshold=0.5, window=200
    )
    assert refreshes >= 1
    assert means[-1].mean() == pytest.approx(9.0, abs=0.5)
    # Before the shift nothing happened.
    np.testing.assert_allclose(means[499], INIT_MEAN)


def test_triggered_stats_are_causal(rng):
    spikes = poisson_stream(rng, 4.0, 600)
    changed = spikes.copy()
    changed[400:] += 20
    m1, _, _ = triggered_stats(spikes, INIT_MEAN, INIT_STD, 100, 0.5, 100)
    m2, _, _ = triggered_stats(changed, INIT_MEAN, INIT_STD, 100, 0.5, 100)
    np.testing.assert_allclose(m1[:401], m2[:401])


# --- alarm_threshold -------------------------------------------------------------


def test_alarm_threshold_sits_above_healthy_scores(rng):
    calib = poisson_stream(rng, 4.0, 2000)
    thr = alarm_threshold(calib, INIT_MEAN, INIT_STD, monitor_halflife=100, percentile=99.0)
    assert 0.0 < thr < 0.5  # small for in-distribution data
    # A 2.5-SD shifted stream scores far above it.
    shifted = poisson_stream(rng, 9.0, 2000)
    _, _, refreshes = triggered_stats(shifted, INIT_MEAN, INIT_STD, 100, thr, 500)
    assert refreshes >= 1
