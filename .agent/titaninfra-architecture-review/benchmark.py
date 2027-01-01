"""Prepare one untraced TitanInfra training run for the generic benchmark comparison.

Run these checks with python -m doctest on this file.

>>> workload = dict(model="demo", inputs="fixed", topology="DP2", precision="bf16",
...                 compile=False, window="steps 11-30", validation=0, checkpoint=10)
>>> run = dict(workload=workload, seconds=20, allocated_gpu_seconds=40, effective_actions=10000,
...            effective_updates=20, peak_allocated_mib=2048)
>>> prepare(run)["higher_is_better"]
{'useful_tokens_per_second': 500.0}
>>> prepare(run)["lower_is_better"]
{'gpu_seconds_per_update': 2.0, 'peak_allocated_mib': 2048}
>>> window = run.copy()
>>> window["wall_seconds"] = window.pop("seconds")
>>> window["effective_loss_tokens"] = window.pop("effective_actions")
>>> prepare(window)["workload"]["token_counter"]
'effective_loss_tokens'
>>> prepare(dict(window, effective_updates=0))
Traceback (most recent call last):
...
ValueError: Expected positive work, elapsed time, GPU allocation, updates and peak memory
>>> prepare(dict(window, traced=True))
Traceback (most recent call last):
...
ValueError: Traced runs cannot establish throughput
>>> prepare(dict(window, workload={"model": "demo"}))
Traceback (most recent call last):
...
ValueError: Incomplete workload descriptor
"""

import argparse
import json
import math
from pathlib import Path


def prepare(run: dict) -> dict:
    """Keep the token definition in the workload identity to prevent mixed comparisons."""
    if not isinstance(run, dict):
        raise ValueError("Expected one JSON object")
    if run.get("traced", False) is not False:
        raise ValueError("Traced runs cannot establish throughput")
    workload = run.get("workload")
    fields = ("model", "inputs", "topology", "precision", "compile", "window", "validation", "checkpoint")
    if not isinstance(workload, dict) or any(workload.get(k) in (None, "") for k in fields):
        raise ValueError("Incomplete workload descriptor")
    counter = "effective_actions" if "effective_actions" in run else "effective_loss_tokens"
    tokens = run.get(counter)
    seconds = run.get("seconds", run.get("wall_seconds"))
    updates = run.get("effective_updates")
    gpu = run.get("allocated_gpu_seconds")
    memory = run.get("peak_allocated_mib")
    if any(
        type(x) not in (float, int) or not math.isfinite(x) or x <= 0 for x in (seconds, tokens, updates, gpu, memory)
    ):
        raise ValueError("Expected positive work, elapsed time, GPU allocation, updates and peak memory")
    if type(tokens) is not int or type(updates) is not int:
        raise ValueError("Token and update counts must be integers")
    return {
        "workload": {**workload, "token_counter": counter},
        "higher_is_better": {"useful_tokens_per_second": tokens / seconds},
        "lower_is_better": {"gpu_seconds_per_update": gpu / updates, "peak_allocated_mib": memory},
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Convert one training measurement to benchmark JSON")
    parser.add_argument("measurement", type=Path)
    args = parser.parse_args()
    try:
        print(json.dumps(prepare(json.loads(args.measurement.read_bytes())), allow_nan=False))
    except (OSError, ValueError, TypeError, OverflowError) as error:
        parser.error(str(error))
