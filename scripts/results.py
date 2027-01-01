"""Shared experiment-results output.

Every experiment script takes two extra flags:

    --results-out PATH   write the run's results dict as JSON (for sweep
                         pods writing to a shared volume, or local runs)
    --wandb              log the same dict to Weights & Biases

stdout tables stay as they are; this is a machine-readable copy of the same
numbers. The JSON payload is {"script", "args", "results"}, with numpy and
Path values converted to plain JSON types. W&B gets the args as config and
every numeric leaf of results as a flat "a/b/c" metric.
"""
import json
from pathlib import Path

import numpy as np


def jsonable(obj):
    """Recursively convert numpy scalars/arrays and Paths to JSON-safe types."""
    if isinstance(obj, dict):
        return {str(k): jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [jsonable(v) for v in obj]
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, np.generic):
        return obj.item()
    return obj


def flatten_metrics(results: dict, prefix: str = "") -> dict:
    """Numeric leaves of a nested dict as {"a/b/c": value}, for wandb.log."""
    flat = {}
    for key, value in results.items():
        name = f"{prefix}{key}"
        if isinstance(value, dict):
            flat.update(flatten_metrics(value, f"{name}/"))
        elif isinstance(value, (int, float, np.generic)) and not isinstance(value, bool):
            flat[name] = float(value)
    return flat


def add_results_args(parser) -> None:
    parser.add_argument("--results-out", type=Path, default=None,
                        help="write results as JSON to this path")
    parser.add_argument("--wandb", action="store_true", help="log results to Weights & Biases")


def emit_results(args, script: str, results: dict) -> None:
    """Write JSON and/or log to W&B, per the flags. No-op without them."""
    payload = jsonable({"script": script, "args": vars(args), "results": results})
    if args.results_out is not None:
        args.results_out.parent.mkdir(parents=True, exist_ok=True)
        args.results_out.write_text(json.dumps(payload, indent=2) + "\n")
        print(f"results written to {args.results_out}")
    if args.wandb:
        import wandb  # deferred: only a dependency of runs that opt in

        run = wandb.init(project="keel", name=script, config=payload["args"])
        run.log(flatten_metrics(payload["results"]))
        run.finish()
