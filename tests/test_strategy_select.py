"""Tests for the pieces Phase 7 adds: the read-in checkpoint loader."""
import numpy as np
import pytest
import torch

from readin_gru import ReadInGRU, load_readin

N_CHANNELS = 8
N_OUT = 7


@pytest.fixture
def rng():
    return np.random.default_rng(0)


def test_load_readin_round_trips(tmp_path, rng):
    torch.manual_seed(0)
    model = ReadInGRU(N_CHANNELS, N_OUT, hidden=16, dropout=0.2, sessions=["S0", "S1"])
    with torch.no_grad():  # make the read-ins distinguishable from identity
        model.readins["S1"].weight.mul_(2.0)
    mean = rng.normal(size=N_CHANNELS).astype(np.float32)
    std = np.abs(rng.normal(size=N_CHANNELS)).astype(np.float32) + 0.5

    path = tmp_path / "ckpt.pt"
    torch.save(
        {
            "state_dict": model.state_dict(),
            "mean": mean,
            "std": std,
            "y_scale": 2.5,
            "sessions": ["S0", "S1"],
            "args": {"hidden": 16, "dropout": 0.2},
        },
        path,
    )

    loaded, l_mean, l_std, l_scale = load_readin(path)

    np.testing.assert_array_equal(l_mean, mean)
    np.testing.assert_array_equal(l_std, std)
    assert l_scale == 2.5
    assert set(loaded.readins.keys()) == {"S0", "S1"}

    x = torch.randn(1, 40, N_CHANNELS)
    model.eval()
    loaded.eval()
    with torch.no_grad():
        for session in ("S0", "S1"):
            expected, _ = model(x, session)
            got, _ = loaded(x, session)
            torch.testing.assert_close(got, expected)
