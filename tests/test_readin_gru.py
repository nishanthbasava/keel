"""Tests for scripts/readin_gru.py. All data is synthetic and tiny, so they run on CPU."""
import numpy as np
import pytest
import torch

from gru_baseline import channel_stats, make_chunks
from readin_gru import (
    ReadInGRU,
    SessionDecoder,
    adapt_readin,
    identity_readin,
)
from ridge_baseline import Recording, r2_by_session

N_CHANNELS = 8
N_OUT = 7


@pytest.fixture
def rng():
    return np.random.default_rng(0)


def make_recording(rng, name="S0_set_1", n_bins=400, channel_map=None):
    """Synthetic day: optionally remap channels to mimic cross-day drift."""
    spikes = rng.poisson(2.0, size=(n_bins, N_CHANNELS)).astype(np.uint8)
    source = spikes if channel_map is None else spikes[:, channel_map]
    kin = (0.01 * source.astype(np.float32)[:, :N_OUT]) + 0.001 * rng.normal(
        size=(n_bins, N_OUT)
    ).astype(np.float32)
    return Recording(name, name.split("_set_")[0], spikes, kin, np.ones(n_bins, dtype=bool))


def make_model(sessions=("S0",), hidden=16):
    torch.manual_seed(0)
    return ReadInGRU(N_CHANNELS, N_OUT, hidden=hidden, dropout=0.0, sessions=sessions)


# --- read-in layers -----------------------------------------------------------


def test_identity_readin_is_a_no_op(rng):
    layer = identity_readin(N_CHANNELS)
    x = torch.randn(5, N_CHANNELS)
    torch.testing.assert_close(layer(x), x)


def test_fresh_model_matches_its_backbone(rng):
    """With identity read-ins, routing through any session equals the bare backbone."""
    model = make_model(sessions=("S0", "S1"))
    model.eval()
    x = torch.randn(1, 30, N_CHANNELS)
    with torch.no_grad():
        direct, _ = model.backbone(x)
        via_s0, _ = model(x, "S0")
        via_s1, _ = model(x, "S1")
    torch.testing.assert_close(via_s0, direct)
    torch.testing.assert_close(via_s1, direct)


def test_mean_readin_averages_weights():
    model = make_model(sessions=("S0", "S1"))
    with torch.no_grad():
        model.readins["S0"].weight.fill_(1.0)
        model.readins["S1"].weight.fill_(3.0)
        model.readins["S0"].bias.fill_(-1.0)
        model.readins["S1"].bias.fill_(1.0)
    mean_layer = model.mean_readin()
    assert torch.all(mean_layer.weight == 2.0)
    assert torch.all(mean_layer.bias == 0.0)


def test_sessions_route_through_their_own_readin():
    model = make_model(sessions=("S0", "S1"))
    with torch.no_grad():
        model.readins["S1"].weight.mul_(2.0)
    model.eval()
    x = torch.randn(1, 20, N_CHANNELS)
    with torch.no_grad():
        out0, _ = model(x, "S0")
        out1, _ = model(x, "S1")
    assert not torch.allclose(out0, out1)


# --- adaptation ---------------------------------------------------------------


def test_adapt_readin_leaves_the_backbone_untouched(rng):
    model = make_model(sessions=("S0",))
    model.freeze_backbone()
    model.add_session("S6", identity_readin(N_CHANNELS))

    rec = make_recording(rng, "S6_set_1")
    mean, std = channel_stats([rec])
    chunks = make_chunks([rec], mean, std, 1.0, chunk_len=100)
    decoder = SessionDecoder(model, "S6", mean, std, 1.0, "cpu")
    backbone_before = copy_of_params(model.backbone)
    s0_before = copy_of_params(model.readins["S0"])

    adapt_readin(model, "S6", chunks, lambda: r2_by_session(decoder, [rec])["S6"],
                 lr=1e-3, max_epochs=2, patience=5, device="cpu")

    for before, after in zip(backbone_before, model.backbone.parameters()):
        torch.testing.assert_close(before, after)
    for before, after in zip(s0_before, model.readins["S0"].parameters()):
        torch.testing.assert_close(before, after)
    # The new session's read-in did change.
    assert any(
        not torch.equal(b, a)
        for b, a in zip(s0_before, model.readins["S6"].parameters())
    )


def copy_of_params(module):
    return [p.detach().clone() for p in module.parameters()]


def test_train_multisession_epoch_applies_the_augment_hook(rng):
    from readin_gru import train_multisession_epoch

    train = [make_recording(rng, "S0_set_1", n_bins=400)]
    mean, std = channel_stats(train)
    chunks = {"S0": make_chunks(train, mean, std, 1.0, chunk_len=100)}
    model = make_model(sessions=("S0",))
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

    calls = []

    def augment(x, rng):
        calls.append(x.shape)
        return x

    train_multisession_epoch(model, chunks, optimizer, 2, np.random.default_rng(0), "cpu", augment)
    assert len(calls) == 2  # 4 chunks in batches of 2
    assert all(shape[-1] == N_CHANNELS for shape in calls)


def test_adapt_readin_recovers_a_channel_permutation(rng):
    """Train a backbone on S0, then adapt only a read-in to a day whose
    channels are permuted. The linear read-in can undo the permutation."""
    train = [make_recording(rng, f"S0_set_{i}", n_bins=800) for i in (1, 2)]
    mean, std = channel_stats(train)
    chunks = {"S0": make_chunks(train, mean, std, 1.0, chunk_len=100)}

    model = make_model(sessions=("S0",), hidden=32)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-2)
    from readin_gru import train_multisession_epoch

    order_rng = np.random.default_rng(0)
    for _ in range(30):
        train_multisession_epoch(model, chunks, optimizer, 8, order_rng, "cpu")

    permutation = np.roll(np.arange(N_CHANNELS), 3)
    day_calib = make_recording(rng, "S6_set_1", n_bins=800, channel_map=permutation)
    day_probe = make_recording(rng, "S6_set_2", n_bins=400, channel_map=permutation)

    model.freeze_backbone()
    model.add_session("S6", model.mean_readin())
    decoder = SessionDecoder(model, "S6", mean, std, 1.0, "cpu")
    before = r2_by_session(decoder, [day_probe])["S6"]

    day_chunks = make_chunks([day_calib], mean, std, 1.0, chunk_len=100)
    adapt_readin(model, "S6", day_chunks,
                 lambda: r2_by_session(decoder, [day_calib])["S6"],
                 lr=1e-2, max_epochs=60, patience=60, device="cpu")
    after = r2_by_session(decoder, [day_probe])["S6"]

    assert after > 0.5
    assert after > before + 0.2
