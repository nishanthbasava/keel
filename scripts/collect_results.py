"""Aggregate experiment JSONs written with --results-out.

    python scripts/collect_results.py results/*.json

Groups files by script, reports every numeric metric as mean +/- std across
runs, and lists which args varied (normally just the seed). This is the
report-side half of the k8s sweep: pods write one JSON each to the shared
volume, this turns the directory into a table.
"""
import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from results import flatten_metrics


def load_payloads(paths: list[Path]) -> list[dict]:
    return [json.loads(p.read_text()) for p in paths]


def varying_args(payloads: list[dict]) -> dict[str, list]:
    """Arg keys that take more than one value across runs, with their values."""
    seen = defaultdict(set)
    for payload in payloads:
        for key, value in payload.get("args", {}).items():
            seen[key].add(json.dumps(value))
    return {k: sorted(json.loads(v) for v in vals) for k, vals in seen.items() if len(vals) > 1}


def aggregate(payloads: list[dict]) -> dict[str, tuple[float, float, int]]:
    """Metric name -> (mean, std, n) across runs. Metrics missing from some
    runs are aggregated over the runs that have them."""
    values = defaultdict(list)
    for payload in payloads:
        for key, value in flatten_metrics(payload.get("results", {})).items():
            values[key].append(value)
    return {
        key: (float(np.mean(v)), float(np.std(v)), len(v)) for key, v in sorted(values.items())
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("paths", nargs="+", type=Path, help="result JSON files")
    parser.add_argument("--json-out", type=Path, default=None, help="also write the aggregate as JSON")
    args = parser.parse_args()

    by_script = defaultdict(list)
    for payload in load_payloads(args.paths):
        by_script[payload.get("script", "?")].append(payload)

    report = {}
    for script, payloads in sorted(by_script.items()):
        stats = aggregate(payloads)
        varied = varying_args(payloads)
        report[script] = {
            "n_runs": len(payloads),
            "varying_args": varied,
            "metrics": {k: {"mean": m, "std": s, "n": n} for k, (m, s, n) in stats.items()},
        }
        print(f"{script}: {len(payloads)} runs"
              + (f", varying {', '.join(varied)}" if varied else ""))
        for key, (mean, std, n) in stats.items():
            note = "" if n == len(payloads) else f"  (n={n})"
            print(f"  {key:<40} {mean:7.3f} +/- {std:.3f}{note}")
        print()

    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(report, indent=2) + "\n")
        print(f"aggregate written to {args.json_out}")


if __name__ == "__main__":
    main()
