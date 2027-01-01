"""Tests for scripts/results.py."""
import argparse
import json
import sys
import types
from pathlib import Path

import numpy as np

from results import add_results_args, emit_results, flatten_metrics, jsonable


def make_args(**overrides):
    parser = argparse.ArgumentParser()
    parser.add_argument("--alpha", type=float, default=1.0)
    parser.add_argument("--out", type=Path, default=Path("runs/x.pt"))
    add_results_args(parser)
    args = parser.parse_args([])
    for key, value in overrides.items():
        setattr(args, key, value)
    return args


# --- jsonable -----------------------------------------------------------------


def test_jsonable_converts_numpy_and_paths():
    payload = jsonable({
        "f32": np.float32(0.5),
        "i64": np.int64(3),
        "arr": np.arange(3),
        "path": Path("a/b"),
        "nested": {"x": np.float64(1.5)},
        "plain": [1, "s", None, True],
    })
    assert payload == {
        "f32": 0.5, "i64": 3, "arr": [0, 1, 2], "path": "a/b",
        "nested": {"x": 1.5}, "plain": [1, "s", None, True],
    }
    json.dumps(payload)  # round-trips without a custom encoder


# --- flatten_metrics ------------------------------------------------------------


def test_flatten_metrics_keeps_numeric_leaves_only():
    flat = flatten_metrics({
        "mean": 0.3,
        "per_session": {"S0": 0.5, "S1": np.float32(0.25)},
        "name": "jitter-heavy",  # strings dropped
        "flag": True,  # bools dropped
    })
    assert flat == {"mean": 0.3, "per_session/S0": 0.5, "per_session/S1": 0.25}


# --- emit_results ----------------------------------------------------------------


def test_emit_results_is_a_noop_without_flags(tmp_path):
    emit_results(make_args(), "demo", {"mean": 0.5})  # must not raise or write
    assert list(tmp_path.iterdir()) == []


def test_emit_results_writes_json(tmp_path):
    out = tmp_path / "nested" / "run.json"
    args = make_args(results_out=out)
    emit_results(args, "demo", {"mean": np.float32(0.5), "scores": {"S0": 0.4}})

    payload = json.loads(out.read_text())
    assert payload["script"] == "demo"
    assert payload["results"] == {"mean": 0.5, "scores": {"S0": 0.4}}
    assert payload["args"]["alpha"] == 1.0
    assert payload["args"]["out"] == "runs/x.pt"  # Path serialised


def test_emit_results_logs_to_wandb_when_enabled(monkeypatch):
    calls = {}

    class FakeRun:
        def log(self, metrics):
            calls["metrics"] = metrics

        def finish(self):
            calls["finished"] = True

    def fake_init(**kwargs):
        calls["init"] = kwargs
        return FakeRun()

    fake = types.ModuleType("wandb")
    fake.init = fake_init
    monkeypatch.setitem(sys.modules, "wandb", fake)

    emit_results(make_args(wandb=True), "demo", {"mean": 0.5, "scores": {"S0": 0.4}})

    assert calls["init"]["project"] == "keel"
    assert calls["init"]["name"] == "demo"
    assert calls["metrics"] == {"mean": 0.5, "scores/S0": 0.4}
    assert calls["finished"]


def test_wandb_is_not_imported_without_the_flag(monkeypatch):
    monkeypatch.setitem(sys.modules, "wandb", None)  # import would raise
    emit_results(make_args(), "demo", {"mean": 0.5})


def test_all_experiment_scripts_expose_the_flags():
    """The sweep entry points must accept --results-out and --wandb."""
    for script in ("gru_baseline", "sweep_gru", "augment_gru", "readin_gru", "strategy_select"):
        module = __import__(script)
        source = Path(module.__file__).read_text()
        assert "add_results_args(parser)" in source, script
        assert "emit_results(args" in source, script
