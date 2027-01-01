"""Tests for scripts/collect_results.py."""
import json
from pathlib import Path

import pytest

from collect_results import aggregate, load_payloads, varying_args


def write_payload(path: Path, seed: int, mean: float, extra_metrics=None):
    payload = {
        "script": "gru_baseline",
        "args": {"seed": seed, "hidden": 256},
        "results": {"minival_mean": mean, "per_session": {"S0": mean + 0.1}},
    }
    if extra_metrics:
        payload["results"].update(extra_metrics)
    path.write_text(json.dumps(payload))
    return payload


def test_aggregate_means_and_stds(tmp_path):
    for seed, value in enumerate((0.5, 0.6, 0.7)):
        write_payload(tmp_path / f"s{seed}.json", seed, value)
    payloads = load_payloads(sorted(tmp_path.glob("*.json")))

    stats = aggregate(payloads)
    mean, std, n = stats["minival_mean"]
    assert mean == pytest.approx(0.6)
    assert std == pytest.approx(0.0816, abs=1e-3)
    assert n == 3
    assert stats["per_session/S0"][0] == pytest.approx(0.7)


def test_varying_args_reports_only_changing_keys(tmp_path):
    for seed in (0, 1, 2):
        write_payload(tmp_path / f"s{seed}.json", seed, 0.5)
    payloads = load_payloads(sorted(tmp_path.glob("*.json")))

    varied = varying_args(payloads)
    assert varied == {"seed": [0, 1, 2]}  # hidden=256 is constant, not listed


def test_aggregate_handles_metrics_missing_from_some_runs(tmp_path):
    write_payload(tmp_path / "a.json", 0, 0.5, extra_metrics={"gap": 0.2})
    write_payload(tmp_path / "b.json", 1, 0.7)
    payloads = load_payloads(sorted(tmp_path.glob("*.json")))

    stats = aggregate(payloads)
    assert stats["gap"] == (0.2, 0.0, 1)  # aggregated over the runs that have it
    assert stats["minival_mean"][2] == 2
