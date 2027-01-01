"""Tests for scripts/deploy_realtime.py. Uses a tiny synthetic checkpoint."""
import numpy as np
import pytest
import torch

from deploy_realtime import DeployedDecoder
from readin_gru import ReadInGRU

N_CHANNELS = 8
N_OUT = 7


@pytest.fixture
def rng():
    return np.random.default_rng(0)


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


def calib_and_eval(rng, rate=4.0, n_calib=600, n_eval=400):
    return rng.poisson(rate, (n_calib, N_CHANNELS)), rng.poisson(rate, (n_eval, N_CHANNELS))


def test_run_is_deterministic_after_reset(checkpoint, rng):
    calib, eval_spikes = calib_and_eval(rng)
    decoder = DeployedDecoder(checkpoint)
    decoder.calibrate(calib)
    first = decoder.run(eval_spikes)
    second = decoder.run(eval_spikes)
    np.testing.assert_allclose(first, second)
    assert first.shape == (len(eval_spikes), N_OUT)


def test_step_is_causal(checkpoint, rng):
    calib, eval_spikes = calib_and_eval(rng)
    changed = eval_spikes.copy()
    cut = 250
    changed[cut:] = 0

    decoder = DeployedDecoder(checkpoint)
    decoder.calibrate(calib)
    a = decoder.run(eval_spikes)
    b = decoder.run(changed)
    np.testing.assert_allclose(a[:cut], b[:cut], atol=1e-6)


def test_monitor_alarms_on_drift_but_not_in_distribution(checkpoint, rng):
    calib, eval_spikes = calib_and_eval(rng)
    # Short halflife so the monitor is out of warmup within the test stream;
    # scores during warmup are noisy and alarms there are not meaningful.
    decoder = DeployedDecoder(checkpoint, monitor_halflife=50)
    decoder.calibrate(calib)
    warmup = 100

    # The EMA score is heavily autocorrelated, so alarm *rates* on short
    # streams are noisy; the robust property is score separation around the
    # threshold: healthy scores sit at/below it, drifted scores far above.
    decoder.reset()
    healthy = [decoder.step(b)[1] for b in eval_spikes]
    assert np.median(healthy[warmup:]) < decoder.threshold

    decoder.reset()
    shifted = rng.poisson(9.0, (400, N_CHANNELS))
    drifted = [decoder.step(b) for b in shifted]
    assert np.median([s for _, s, _ in drifted[warmup:]]) > 3 * decoder.threshold
    assert np.mean([a for _, _, a in drifted[warmup:]]) > 0.9  # alarm pinned on


def test_calibrate_resets_between_days(checkpoint, rng):
    decoder = DeployedDecoder(checkpoint)
    calib_a, eval_a = calib_and_eval(rng, rate=3.0)
    calib_b, _ = calib_and_eval(rng, rate=8.0)

    decoder.calibrate(calib_a)
    day_a = decoder.run(eval_a)
    decoder.calibrate(calib_b)  # a different day's stats
    decoder.calibrate(calib_a)  # back again: same stats, same output
    np.testing.assert_allclose(decoder.run(eval_a), day_a)


def test_ema_mode_adapts_where_static_does_not(checkpoint, rng):
    calib, _ = calib_and_eval(rng, rate=4.0)
    drifted = rng.poisson(9.0, (3000, N_CHANNELS))  # stream far from morning stats

    static = DeployedDecoder(checkpoint)
    static.calibrate(calib)
    ema = DeployedDecoder(checkpoint, ema_halflife=200)
    ema.calibrate(calib)

    static.run(drifted)
    ema.run(drifted)
    # The EMA decoder's working stats have moved toward the drifted stream.
    assert np.abs(ema._stats()[0] - 9.0).mean() < 0.5
    assert np.abs(static._stats()[0] - 9.0).mean() > 4.0
