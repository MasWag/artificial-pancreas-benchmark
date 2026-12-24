"""Fixed-input benchmark traces and robustness values, for cross-environment comparison.

Run it in the benchmark's reference environment (``requirements/py312-lock.txt``, without the
ConBO packages) to regenerate the fixture::

    .venv/bin/python examples/conbo-ls/tests/make_reference.py examples/conbo-ls/tests/reference_traces.json

``test_reference_traces.py`` runs the same cases in the ConBO environment and compares them with
the fixture and, when the reference interpreter is available, with a fresh run of this script.
Only apbench is imported, so the script itself is environment-neutral.
"""

from __future__ import annotations

import hashlib
import json
import logging
import platform
import sys
from importlib.metadata import version

import numpy as np

from apbench import Benchmark, BenchmarkConfig
from apbench.properties import default_properties, evaluate

CONTROLLERS = ("rppo", "ppo", "nominal-basal")
#: Admissible meal sequences (grams per 30-minute interval) covering fasting, single and repeated
#: meals, the rolling-window limit and the total-intake limit.
SEQUENCES = {
    "fasting": [0.0] * 24,
    "readme": [80.0, 0.0, 40.0] + [0.0] * 21,
    "rolling_limit": [80.0, 20.0, 20.0, 0.0] * 2 + [0.0] * 16,
    "total_limit": [20.0] * 15 + [0.0] * 9,
    "spaced_max": [80.0, 0.0, 0.0, 0.0, 40.0, 0.0, 0.0, 0.0, 80.0] + [0.0] * 15,
    "fractional": [37.25, 0.5, 12.125, 0.0, 66.75, 3.0] + [0.0] * 18,
}
TRACE_ARRAYS = (
    "minute_time", "glucose", "cgm_sample", "meal", "cho_intake", "requested_basal", "delivered_rate",
    "ctrl_time", "ctrl_cgm", "ctrl_bg", "ctrl_done",
)  # fmt: skip


def trace_digest(trace) -> str:
    h = hashlib.sha256()
    for name in TRACE_ARRAYS:
        h.update(name.encode())
        h.update(np.ascontiguousarray(getattr(trace, name)).tobytes())
    h.update(np.ascontiguousarray(trace.outputs()).tobytes())
    return h.hexdigest()


def cases() -> dict:
    logging.getLogger("simglucose").setLevel(logging.WARNING)
    properties = default_properties(720)
    out = {}
    for controller in CONTROLLERS:
        bench = Benchmark(BenchmarkConfig(controller=controller))
        for name, meals in SEQUENCES.items():
            trace = bench.simulate(meals)
            out[f"{controller}/{name}"] = {
                "sha256": trace_digest(trace),
                "robustness": evaluate(properties, trace),
                "glucose_min": float(np.min(trace.glucose)),
                "glucose_max": float(np.max(trace.glucose)),
                "insulin_total_u": float(np.sum(trace.delivered_rate)),
            }
    return out


def environment() -> dict:
    return {
        "python": platform.python_version(),
        "platform": f"{platform.system()} {platform.machine()}",
        **{p: version(p) for p in ("numpy", "scipy", "pandas", "torch", "stable-baselines3", "rtamt")},
    }


if __name__ == "__main__":
    result = {"environment": environment(), "cases": cases()}
    text = json.dumps(result, indent=1)
    if len(sys.argv) > 1:
        with open(sys.argv[1], "w") as f:
            f.write(text + "\n")
    else:
        print(text)
