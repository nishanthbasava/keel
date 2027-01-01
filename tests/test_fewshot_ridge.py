"""Tests for scripts/fewshot_ridge.py. All data is synthetic, so no download is needed."""
import numpy as np
import pytest

from fewshot_ridge import combine, recenter, split_recording
from ridge_baseline import Recording, WienerFilter, lagged_features, r2_by_session

N_CHANNELS = 12
N_OUT = 7
N_LAGS = 4


@pytest.fixture
def rng():
    return np.random.default_rng(0)


@pytest.fixture
def true_weights(rng):
    return rng.normal(size=(N_CHANNELS * N_LAGS, N_OUT))


def make_recording(rng, true_weights, name="S0_set_1", n_bins=2000, noise=0.1, bias=0.0):
    spikes = rng.poisson(2.0, size=(n_bins, N_CHANNELS)).astype(np.uint8)
    kin = lagged_features(spikes, N_LAGS) @ true_weights + bias
    kin = (kin + noise * rng.normal(size=kin.shape)).astype(np.float32)
    eval_mask = np.ones(n_bins, dtype=bool)
    return Recording(name, name.split("_set_")[0], spikes, kin, eval_mask)


# --- split_recording ----------------------------------------------------------


def test_split_recording_cuts_the_mask_not_the_data(rng, true_weights):
    rec = make_recording(rng, true_weights, n_bins=100)
    rec.eval_mask[40:45] = False
    head, tail = split_recording(rec, 0.8)

    # Spikes and kin stay whole so lagged features keep their history.
    assert head.spikes is rec.spikes and tail.spikes is rec.spikes
    assert not head.eval_mask[80:].any()
    assert not tail.eval_mask[:80].any()
    # The two halves partition the original scored bins.
    np.testing.assert_array_equal(head.eval_mask | tail.eval_mask, rec.eval_mask)
    assert not (head.eval_mask & tail.eval_mask).any()


def test_split_recording_does_not_mutate_the_original(rng, true_weights):
    rec = make_recording(rng, true_weights, n_bins=100)
    before = rec.eval_mask.copy()
    split_recording(rec, 0.5)
    np.testing.assert_array_equal(rec.eval_mask, before)


# --- recenter -----------------------------------------------------------------


def test_recenter_fixes_a_pure_bias_shift(rng, true_weights):
    train = make_recording(rng, true_weights, "S0_set_1")
    shift = np.arange(N_OUT, dtype=np.float64)  # constant offset per output dim
    calib = make_recording(rng, true_weights, "S6_set_1", bias=shift)
    probe = make_recording(rng, true_weights, "S6_set_2", bias=shift)

    base = WienerFilter(N_LAGS).fit([train]).solve(alpha=1.0)
    adapted = recenter(base, [calib])

    assert adapted.weights is base.weights
    np.testing.assert_allclose(adapted.bias, base.bias + shift, atol=0.05)
    before = r2_by_session(base, [probe])["S6"]
    after = r2_by_session(adapted, [probe])["S6"]
    assert after > 0.9 > before


def test_recenter_is_identity_on_the_training_distribution(rng, true_weights):
    train = make_recording(rng, true_weights, "S0_set_1")
    base = WienerFilter(N_LAGS).fit([train]).solve(alpha=1.0)
    adapted = recenter(base, [train])
    np.testing.assert_allclose(adapted.bias, base.bias, atol=1e-6)


# --- combine ------------------------------------------------------------------


def test_combine_with_weight_one_equals_pooled_fit(rng, true_weights):
    rec_a = make_recording(rng, true_weights, "S0_set_1", noise=1.0)
    rec_b = make_recording(rng, true_weights, "S6_set_1", noise=1.0)
    alpha = 10.0

    pooled = combine(
        WienerFilter(N_LAGS).fit([rec_a]), WienerFilter(N_LAGS).fit([rec_b]), weight=1
    ).solve(alpha)
    reference = WienerFilter(N_LAGS).fit([rec_a, rec_b]).solve(alpha)

    np.testing.assert_allclose(pooled.weights, reference.weights, atol=1e-8)
    np.testing.assert_allclose(pooled.bias, reference.bias, atol=1e-8)


def test_combine_weight_repeats_the_extra_data(rng, true_weights):
    rec_a = make_recording(rng, true_weights, "S0_set_1", noise=1.0)
    rec_b = make_recording(rng, true_weights, "S6_set_1", noise=1.0, n_bins=500)
    alpha = 10.0

    weighted = combine(
        WienerFilter(N_LAGS).fit([rec_a]), WienerFilter(N_LAGS).fit([rec_b]), weight=3
    ).solve(alpha)
    reference = WienerFilter(N_LAGS).fit([rec_a, rec_b, rec_b, rec_b]).solve(alpha)

    np.testing.assert_allclose(weighted.weights, reference.weights, atol=1e-8)
    np.testing.assert_allclose(weighted.bias, reference.bias, atol=1e-8)


def test_combine_does_not_mutate_its_inputs(rng, true_weights):
    base = WienerFilter(N_LAGS).fit([make_recording(rng, true_weights, "S0_set_1")])
    extra = WienerFilter(N_LAGS).fit([make_recording(rng, true_weights, "S6_set_1")])
    base_xtx, extra_xtx = base.xtx.copy(), extra.xtx.copy()

    combine(base, extra, weight=10).solve(alpha=1.0)

    np.testing.assert_array_equal(base.xtx, base_xtx)
    np.testing.assert_array_equal(extra.xtx, extra_xtx)


def test_large_weight_tracks_the_new_session(rng, true_weights):
    """With a big enough weight, the blend behaves like the new day's own fit."""
    old = make_recording(rng, true_weights, "S0_set_1")
    new_weights = rng.normal(size=(N_CHANNELS * N_LAGS, N_OUT))  # different decoder
    new_calib = make_recording(rng, new_weights, "S6_set_1")
    new_probe = make_recording(rng, new_weights, "S6_set_2")

    base = WienerFilter(N_LAGS).fit([old])
    sess = WienerFilter(N_LAGS).fit([new_calib])
    blend = combine(base, sess, weight=1000).solve(alpha=1.0)
    scratch = sess.solve(alpha=1.0)

    blend_r2 = r2_by_session(blend, [new_probe])["S6"]
    scratch_r2 = r2_by_session(scratch, [new_probe])["S6"]
    assert blend_r2 > 0.9
    assert blend_r2 == pytest.approx(scratch_r2, abs=0.02)
