"""Run FlexiFal's DTFal engine on the artificial-pancreas benchmark.

Requires the APBENCH connector change in the selected FlexiFal checkout. See
README.md for applying the small source patch and installing dependencies.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import platform
import subprocess
import sys
from importlib.metadata import version
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "src"))

from apbench.properties import default_properties  # noqa: E402
from apbench.admissibility import REFERENCE_CONSTRAINTS  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--flexifal-dir", type=Path, required=True,
                        help="path to the FlexiFal checkout with the APBENCH connector change")
    parser.add_argument("--properties", nargs="+", default=None,
                        help="property names (default: all benchmark default properties)")
    parser.add_argument("--controller", choices=("rppo", "ppo", "nominal-basal"), default="rppo")
    parser.add_argument("--initial-traj", type=int, default=20)
    parser.add_argument("--ran-simu", type=int, default=10)
    parser.add_argument("--retrain", type=int, default=None,
                        help="maximum decision-tree retraining rounds (default: enough to use the simulation budget)")
    parser.add_argument("--ce", type=int, default=1, help="stop after this many real counterexamples per property")
    parser.add_argument("--seed", type=int, default=1,
                        help="random seed for repeatable sampling (different seeds explore different candidates)")
    parser.add_argument("--max-simulations", type=int, default=100,
                        help="maximum SUT simulations per property (default: 100)")
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--python", default=sys.executable, help="Python environment with apbench and FlexiFal dependencies")
    args = parser.parse_args()
    if args.output_dir is None:
        args.output_dir = Path(f"results/flexifal-{args.controller}-100")
    if args.initial_traj < 1 or args.ran_simu < 0 or args.ce < 1:
        parser.error("--initial-traj and --ce must be positive; --ran-simu must be non-negative")
    if args.retrain is not None and args.retrain < 1:
        parser.error("--retrain must be positive")
    if args.max_simulations < 1:
        parser.error("--max-simulations must be positive")
    simulation_budget = args.max_simulations
    retrain = args.retrain
    if retrain is None:
        candidates_per_round = max(1, args.ran_simu)
        retrain = max(1, math.ceil(max(0, simulation_budget - args.initial_traj) / candidates_per_round))

    flexifal_dir = args.flexifal_dir.resolve()
    cli = flexifal_dir / "source" / "FlexiFal.py"
    if not cli.is_file():
        parser.error(f"FlexiFal CLI not found: {cli}")
    if "apbench_engine.run" not in cli.read_text() or not (cli.parent / "apbench_engine.py").is_file():
        parser.error("FlexiFal checkout is not patched for APBENCH; apply flexifal-apbench.patch first")
    property_map = {p.name: p for p in default_properties(
        REFERENCE_CONSTRAINTS.interval_minutes * REFERENCE_CONSTRAINTS.horizon_steps
    )}
    names = list(property_map) if args.properties is None else args.properties
    if not names or len(set(names)) != len(names) or any(n not in property_map for n in names):
        parser.error(f"properties must be distinct names from {list(property_map)}")

    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    extra_paths = [str(ROOT / "src"), str(HERE), str(flexifal_dir / "source")]
    env["PYTHONPATH"] = os.pathsep.join(extra_paths + ([env["PYTHONPATH"]] if env.get("PYTHONPATH") else []))
    results = []
    for name in names:
        prop_dir = output_dir / name
        prop_dir.mkdir(parents=True, exist_ok=True)
        config_path = prop_dir / "apbench.json"
        config_path.write_text(json.dumps({"property": name, "controller": args.controller,
                                          "seed": args.seed, "max_simulations": simulation_budget,
                                          "output_dir": str(prop_dir)}, indent=2) + "\n")
        command = [args.python, str(cli), "--e", "DTFal", "--CPS_Rep", "APBENCH",
                   "--initial", str(config_path), "--initial_traj", str(args.initial_traj),
                   "--ran_simu", str(args.ran_simu), "--CE", str(args.ce),
                   "--retrain", str(retrain), "--out", str(prop_dir / "flexifal_stats.csv")]
        print(f"Running FlexiFal DTFal for {name}: {' '.join(command)}", flush=True)
        subprocess.run(command, cwd=flexifal_dir / "source", env=env, check=True)
        summary = json.loads((prop_dir / "summary.json").read_text())
        results.append(summary)

    aggregate = {
        "tool": "FlexiFal DTFal", "benchmark": "artificial-pancreas-benchmark",
        "controller": args.controller, "seed": args.seed,
        "environment": {"python": platform.python_version(), "scikit_learn": version("scikit-learn"),
                        "rtamt": version("rtamt")},
        "parameters": {"initial_traj": args.initial_traj, "ran_simu_per_retrain": args.ran_simu,
                       "retrain": retrain, "CE": args.ce,
                       "max_simulations_per_property": simulation_budget},
        "properties": results,
        "total_simulations": sum(row["total_simulations"] for row in results),
        "falsified_properties": [row["property"] for row in results if row["falsified"]],
    }
    (output_dir / "summary.json").write_text(json.dumps(aggregate, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
