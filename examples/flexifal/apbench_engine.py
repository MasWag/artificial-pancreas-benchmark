"""DTFal connector for the artificial-pancreas benchmark.

This module is imported by the small APBENCH branch in FlexiFal's CLI. It keeps
the benchmark-specific simulation, input mapping, robustness, and result writing
beside the benchmark integration while FlexiFal retains the DTFal search loop.
"""

from __future__ import annotations

import csv
import json
import random
import platform
import tempfile
import time
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd
from trainer import DTR

from apbench import SIMGLUCOSE_REVISION, Benchmark, BenchmarkConfig
from apbench.admissibility import REFERENCE_CONSTRAINTS, is_admissible, remaining_allowance
from apbench.properties import default_properties, trace_signals


def _meals_from_unit(values: list[float]) -> list[float]:
    meals = []
    for value in values:
        meals.append(float(np.clip(value, 0.0, 1.0)) * remaining_allowance(meals))
    if not is_admissible(meals):
        raise AssertionError(f"DTFal produced inadmissible meals: {meals}")
    return meals


def _property(name: str):
    horizon = REFERENCE_CONSTRAINTS.interval_minutes * REFERENCE_CONSTRAINTS.horizon_steps
    props = {p.name: p for p in default_properties(horizon)}
    if name not in props:
        raise ValueError(f"unknown default property {name!r}; choose one of {list(props)}")
    return props[name]


def run(initial: str, initial_traj: int, ran_simu: int, ce_target: int, retrain: int, output_file: str) -> None:
    """Run one DTFal campaign; ``initial`` is a JSON benchmark configuration."""
    cfg_path = Path(initial).resolve()
    config = json.loads(cfg_path.read_text())
    prop = _property(config["property"])
    controller = config.get("controller", "rppo")
    seed = int(config.get("seed", 1))
    max_simulations = int(config.get("max_simulations") or 100)
    if max_simulations < 1:
        raise ValueError("max_simulations must be positive")
    rng = np.random.default_rng(seed)
    py_rng = random.Random(seed)
    dim = REFERENCE_CONSTRAINTS.horizon_steps
    benchmark_config = BenchmarkConfig(controller=controller)
    benchmark = Benchmark(benchmark_config)
    output_dir = Path(config["output_dir"]).resolve()
    ce_dir = output_dir / "counterexamples"
    ce_dir.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(parents=True, exist_ok=True)
    run_path = output_dir / "runs.csv"
    start = time.perf_counter()
    xs: list[list[float]] = []
    ys: list[float] = []
    records = []
    falsified = 0
    first_ce = None

    def evaluate(x: list[float], phase: str, iteration: int):
        nonlocal falsified, first_ce
        meals = _meals_from_unit(x)
        trace = benchmark.simulate(meals)
        robustness = float(prop.robustness(trace_signals(trace)))
        sim_no = len(records) + 1
        records.append({"simulation": sim_no, "iteration": iteration, "phase": phase,
                        "meals": " ".join(repr(m) for m in meals), prop.name: robustness})
        xs.append(list(x))
        ys.append(robustness)
        if robustness < 0.0:
            falsified += 1
            if first_ce is None:
                first_ce = {"simulation": sim_no, "meals": meals, "trace": trace,
                            "robustness": robustness, "iteration": iteration}
        return robustness

    # Initial DTFal dataset.
    for _ in range(min(max(1, initial_traj), max_simulations)):
        evaluate(rng.random(dim).tolist(), "initial", 0)
        if falsified >= ce_target:
            break

    # Use FlexiFal's own DTR trainer to fit the robustness tree and extract
    # negative or closest-to-zero leaf ranges, then validate candidates on the SUT.
    for iteration in range(1, max(1, retrain) + 1):
        if falsified >= ce_target:
            break
        with tempfile.TemporaryDirectory(prefix="flexifal-apbench-") as work:
            x_path, y_path = Path(work) / "input.csv", Path(work) / "robustness.csv"
            pd.DataFrame(xs, columns=[f"x{i:02d}" for i in range(dim)]).to_csv(x_path, index=False)
            pd.DataFrame({"robustness": ys}).to_csv(y_path, index=False)
            leaf_ranges = DTR(str(x_path), str(y_path)).train()
        ranges = []
        seen = set()
        for leaf_range in leaf_ranges.values():
            low = np.clip(np.asarray(leaf_range["min"], dtype=float), 0.0, 1.0)
            high = np.clip(np.asarray(leaf_range["max"], dtype=float), 0.0, 1.0)
            key = (tuple(low), tuple(high))
            if key not in seen:
                seen.add(key)
                ranges.append((low, high))

        for _ in range(min(max(0, ran_simu), max_simulations - len(records))):
            low, high = ranges[py_rng.randrange(len(ranges))]
            evaluate(rng.uniform(low, high).tolist(), "dtfal", iteration)
            if falsified >= ce_target:
                break
            if len(records) >= max_simulations:
                break

    with run_path.open("w", newline="") as f:
        columns = ["simulation", "iteration", "phase", "meals", prop.name]
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        writer.writerows(records)

    elapsed = time.perf_counter() - start
    counterexample = None
    if first_ce is not None:
        trace = first_ce.pop("trace")
        prefix = ce_dir / prop.name
        trace.save(prefix)
        meals_file = ce_dir / f"{prop.name}_meals.json"
        meals_file.write_text(json.dumps({"property": prop.name, "simulation": first_ce["simulation"],
                                          "robustness": first_ce["robustness"], "meals": first_ce["meals"],
                                          "admissible": is_admissible(first_ce["meals"])}, indent=2) + "\n")
        counterexample = str(meals_file.relative_to(output_dir))
    summary = {
        "tool": "FlexiFal DTFal", "flexifal_engine": "DTFal", "benchmark": "artificial-pancreas-benchmark",
        "property": prop.name, "formula": prop.formula, "controller": controller, "seed": seed,
        "simglucose_revision": SIMGLUCOSE_REVISION,
        "simulator_config": benchmark_config.describe(),
        "parameters": {"initial_traj": initial_traj, "ran_simu_per_retrain": ran_simu,
                       "retrain": retrain, "CE": ce_target, "max_simulations": max_simulations,
                       "tree": "FlexiFal trainer.DTR (sklearn DecisionTreeRegressor)"},
        "environment": {"python": platform.python_version(), "scikit_learn": version("scikit-learn"),
                        "rtamt": version("rtamt")},
        "input_mapping": "24 x_k in [0,1]; sequentially map m_k=x_k*remaining_allowance(previous meals)",
        "total_simulations": len(records), "total_simulated_minutes": len(records) * 720,
        "falsified": bool(first_ce), "counterexample": counterexample,
        "falsified_at_simulation": first_ce["simulation"] if first_ce else None,
        "best_robustness": min(ys) if ys else None, "wall_time_s": elapsed,
        "status": "FALSIFIED" if first_ce else "BUDGET_EXHAUSTED",
    }
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    if output_file:
        Path(output_file).parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame([{"epoch": retrain, "training samples": len(xs),
                       "Random simulations": max(0, len(records) - initial_traj),
                       "CE": falsified, "Total Time": elapsed}]).to_csv(output_file, index=False)
