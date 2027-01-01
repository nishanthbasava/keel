"""Tests for scripts/ridge_baseline.py. All data is synthetic, so no download is needed."""
import numpy as np
import pytest
from sklearn.linear_model import Ridge

from ridge_baseline import (
    Recording,
    WienerFilter,
    exclude_minival_bins,
    lagged_features,
    mean_r2,
    r2_by_session,
    scored_rows,
    session_index,
)

N_CHANNELS = 12
N_OUT = 7
N_LAGS = 4


@pytest.fixture
def rng():
    return np.random.default_rng(0)


@pytest.fixture
def true_weights(rng):
    """A known linear decoder: (N_CHANNELS * N_LAGS, N_OUT)."""
    return rng.normal(size=(N_CHANNELS * N_LAGS, N_OUT))


def make_recording(rng, true_weights, name="S0_set_1", n_bins=2000, noise=0.1):
    """Poisson spike counts with velocities generated from true_weights plus noise."""
    spikes = rng.poisson(2.0, size=(n_bins, N_CHANNELS)).astype(np.uint8)
    kin = lagged_features(spikes, N_LAGS) @ true_weights
    kin = (kin + noise * rng.normal(size=kin.shape)).astype(np.float32)
    eval_mask = np.ones(n_bins, dtype=bool)
    return Recording(name, name.split("_set_")[0], spikes, kin, eval_mask)


# --- lagged_features ---------------------------------------------------------


def test_lagged_features_shape_and_layout(rng):
    spikes = rng.poisson(2.0, size=(30, N_CHANNELS))
    feats = lagged_features(spikes, n_lags=3)

    assert feats.shape == (30, N_CHANNELS * 3)
    # Row t is [x_t, x_{t-1}, x_{t-2}].
    t = 10
    np.testing.assert_array_equal(feats[t, :N_CHANNELS], spikes[t])
    np.testing.assert_array_equal(feats[t, N_CHANNELS : 2 * N_CHANNELS], spikes[t - 1])
    np.testing.assert_array_equal(feats[t, 2 * N_CHANNELS :], spikes[t - 2])


def test_lagged_features_zero_pads_the_start(rng):
    spikes = rng.poisson(2.0, size=(30, N_CHANNELS)) + 1  # no zeros in the data itself
    feats = lagged_features(spikes, n_lags=3)

    # Bin 0 has no history; bin 1 has one bin of history.
    assert not feats[0, N_CHANNELS:].any()
    assert not feats[1, 2 * N_CHANNELS :].any()
    np.testing.assert_array_equal(feats[1, N_CHANNELS : 2 * N_CHANNELS], spikes[0])


def test_lagged_features_are_causal(rng):
    spikes = rng.poisson(2.0, size=(50, N_CHANNELS))
    changed = spikes.copy()
    cut = 30
    changed[cut:] = rng.poisson(9.0, size=changed[cut:].shape)

    before = lagged_features(spikes, N_LAGS)
    after = lagged_features(changed, N_LAGS)
    np.testing.assert_array_equal(before[:cut], after[:cut])


# --- WienerFilter ------------------------------------------------------------


def test_predictions_are_causal(rng, true_weights):
    rec = make_recording(rng, true_weights)
    model = WienerFilter(N_LAGS).fit([rec]).solve(alpha=1.0)

    changed = rec.spikes.copy()
    cut = 1200
    changed[cut:] = 0

    np.testing.assert_array_equal(
        model.predict(rec.spikes)[:cut], model.predict(changed)[:cut]
    )


def test_matches_sklearn_ridge(rng, true_weights):
    recs = [make_recording(rng, true_weights, f"S0_set_{i}", noise=1.0) for i in (1, 2)]
    alpha = 50.0
    model = WienerFilter(N_LAGS).fit(recs).solve(alpha)

    x = np.concatenate([lagged_features(r.spikes, N_LAGS) for r in recs]).astype(np.float64)
    y = np.concatenate([r.kin for r in recs]).astype(np.float64)
    reference = Ridge(alpha=alpha).fit(x, y)

    np.testing.assert_allclose(model.weights, reference.coef_.T, atol=1e-8)
    np.testing.assert_allclose(model.bias, reference.intercept_, atol=1e-6)


def test_recovers_a_known_decoder(rng, true_weights):
    train = [make_recording(rng, true_weights, f"S{s}_set_1") for s in (0, 1)]
    test = [make_recording(rng, true_weights, f"S{s}_set_2") for s in (0, 1)]
    model = WienerFilter(N_LAGS).fit(train).solve(alpha=1.0)

    scores = r2_by_session(model, test)
    assert set(scores) == {"S0", "S1"}
    assert mean_r2(scores) > 0.9


def test_solve_can_be_called_again_with_another_alpha(rng, true_weights):
    rec = make_recording(rng, true_weights, noise=1.0)
    model = WienerFilter(N_LAGS).fit([rec])

    weak = model.solve(alpha=1.0).weights.copy()
    strong = model.solve(alpha=1e6).weights.copy()
    again = model.solve(alpha=1.0).weights

    assert np.abs(strong).sum() < np.abs(weak).sum()  # more shrinkage
    np.testing.assert_allclose(again, weak)  # solve() does not mutate the fit


# --- masking -----------------------------------------------------------------


def test_scored_rows_drops_masked_and_nan_bins(rng, true_weights):
    rec = make_recording(rng, true_weights, n_bins=100)
    rec.eval_mask[:10] = False
    rec.kin[20:25, 3] = np.nan

    rows = scored_rows(rec)
    assert not rows[:10].any()
    assert not rows[20:25].any()
    assert rows.sum() == 100 - 10 - 5


def test_unscored_bins_do_not_affect_fit_or_score(rng, true_weights):
    clean = make_recording(rng, true_weights)
    dirty = Recording(
        clean.name, clean.session, clean.spikes, clean.kin.copy(), clean.eval_mask.copy()
    )
    # Corrupt labels in bins that must be ignored: some masked out, some NaN.
    dirty.eval_mask[100:200] = False
    dirty.kin[100:200] = 1e6
    dirty.kin[300:350] = np.nan

    reference = Recording(
        clean.name, clean.session, clean.spikes, clean.kin, clean.eval_mask.copy()
    )
    reference.eval_mask[100:200] = False
    reference.eval_mask[300:350] = False

    model_dirty = WienerFilter(N_LAGS).fit([dirty]).solve(alpha=1.0)
    model_ref = WienerFilter(N_LAGS).fit([reference]).solve(alpha=1.0)

    assert np.isfinite(model_dirty.weights).all()
    np.testing.assert_allclose(model_dirty.weights, model_ref.weights)
    assert r2_by_session(model_dirty, [dirty]) == pytest.approx(
        r2_by_session(model_ref, [reference])
    )


# --- minival overlap ----------------------------------------------------------


def test_exclude_minival_bins_masks_the_prefix(rng, true_weights):
    calib = make_recording(rng, true_weights, "S0_set_1", n_bins=500)
    minival = Recording(
        "S0_set_1", "S0", calib.spikes[:120].copy(), calib.kin[:120].copy(),
        np.ones(120, dtype=bool),
    )
    other = make_recording(rng, true_weights, "S1_set_1", n_bins=300)

    excluded = exclude_minival_bins([calib, other], [minival])

    assert excluded == 120
    assert not calib.eval_mask[:120].any()
    assert calib.eval_mask[120:].all()
    assert other.eval_mask.all()  # no matching minival file, untouched
    # Spikes stay whole: the masked prefix still serves as causal history.
    assert len(calib.spikes) == 500


def test_exclude_minival_bins_rejects_a_non_prefix(rng, true_weights):
    calib = make_recording(rng, true_weights, "S0_set_1", n_bins=500)
    impostor = make_recording(rng, true_weights, "S0_set_1", n_bins=120)

    with pytest.raises(ValueError, match="not a prefix"):
        exclude_minival_bins([calib], [impostor])


# --- session ordering --------------------------------------------------------


def test_sessions_sort_by_day_not_alphabetically():
    sessions = ["S10", "S2", "S0", "S12", "S1"]
    assert sorted(sessions, key=session_index) == ["S0", "S1", "S2", "S10", "S12"]
