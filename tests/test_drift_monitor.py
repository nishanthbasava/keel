"""Tests for scripts/drift_monitor.py. All data is synthetic, so no download is needed."""
import numpy as np
import pytest

from drift_monitor import DriftMonitor, calibration_scores, spearman, steady_scores
from ridge_baseline import Recording

N_CHANNELS = 12


@pytest.fixture
def rng():
    return np.random.default_rng(0)


@pytest.fixture
def monitor():
    # Training distribution: Poisson(4) counts -> mean 4, std 2.
    mean = np.full(N_CHANNELS, 4.0)
    std = np.full(N_CHANNELS, 2.0)
    return DriftMonitor(mean, std, halflife_bins=50)


def in_distribution(rng, n_bins=2000):
    return rng.poisson(4.0, size=(n_bins, N_CHANNELS))


def test_stays_low_in_distribution(monitor, rng):
    scores = monitor.scores(in_distribution(rng))
    # EMA of z-scores with halflife 50 has std well under 0.2 per channel;
    # the mean of absolute values across 12 channels stays small.
    assert scores[100:].max() < 0.3


def test_detects_a_mean_shift(monitor, rng):
    spikes = in_distribution(rng)
    spikes[1000:] = rng.poisson(8.0, size=(1000, N_CHANNELS))  # +2 train SDs

    scores = monitor.scores(spikes)
    before = scores[500:1000].mean()
    after = scores[1500:].mean()
    assert after > before + 1.0
    assert after == pytest.approx(2.0, abs=0.4)  # shift is 4 counts = 2 SDs


def test_score_units_are_train_sds(monitor):
    # Constant input exactly one SD above the mean on every channel.
    spikes = np.full((500, N_CHANNELS), 6.0)
    scores = monitor.scores(spikes)
    # Bias correction makes the score exact from the first bin.
    assert scores[0] == pytest.approx(1.0, abs=1e-9)
    assert scores[-1] == pytest.approx(1.0, abs=1e-9)


def test_update_is_causal_and_stateful(monitor, rng):
    spikes = in_distribution(rng, 300)
    streamed = [monitor.update(b) for b in spikes.astype(np.float64)]
    batch = monitor.scores(spikes)  # scores() resets, then streams
    np.testing.assert_allclose(streamed, batch)


def test_reset_clears_state(monitor, rng):
    monitor.scores(np.full((200, N_CHANNELS), 20.0))  # drive the EMA far from 0
    scores = monitor.scores(in_distribution(rng))  # scores() resets first
    assert scores[100:].max() < 0.3


def test_steady_scores_drops_warmup(monitor, rng):
    rec = Recording("S0_set_1", "S0", in_distribution(rng, 400), None, None)
    scores = steady_scores(monitor, rec)
    assert len(scores) == 400 - 50  # halflife is 50 bins

    short = Recording("S0_set_2", "S0", in_distribution(rng, 60), None, None)
    assert len(steady_scores(monitor, short)) == 30  # keeps the tail half


def test_calibration_scores_respect_the_eval_mask(monitor, rng):
    spikes = in_distribution(rng, 400)
    eval_mask = np.ones(400, dtype=bool)
    eval_mask[100:200] = False  # e.g. a masked-out minival prefix region
    rec = Recording("S0_set_1", "S0", spikes, None, eval_mask)

    scores = calibration_scores(monitor, rec)
    # Warmup (50 bins) and the masked region (100) are both gone.
    assert len(scores) == 400 - 50 - 100


def test_spearman_matches_known_cases():
    x = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    assert spearman(x, x**3) == pytest.approx(1.0)  # monotone -> 1 regardless of shape
    assert spearman(x, -x) == pytest.approx(-1.0)
    noisy = np.array([1.0, 3.0, 2.0, 5.0, 4.0])
    assert 0.5 < spearman(x, noisy) < 1.0
