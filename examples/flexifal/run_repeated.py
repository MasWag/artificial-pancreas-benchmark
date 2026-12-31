"""Run FlexiFal DTFal for several seeds and aggregate falsification metrics."""

from __future__ import annotations

import argparse
import csv
import json
import math
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "src"))

from apbench.properties import default_properties  # noqa: E402
from apbench.admissibility import REFERENCE_CONSTRAINTS  # noqa: E402


def collect(output_dir: Path, seeds: list[int], properties: list[str], controller: str,
            max_simulations: int, initial_traj: int, ran_simu: int, retrain: int, ce: int) -> dict:
    per_seed: dict[int, dict] = {}
    for seed in seeds:
        summary_path = output_dir / f"seed-{seed}" / "summary.json"
        if summary_path.exists():
            per_seed[seed] = json.loads(summary_path.read_text())

    aggregate_properties = []
    table_rows = []
    for name in properties:
        entries = []
        for seed in seeds:
            seed_summary = per_seed.get(seed)
            if seed_summary is None:
                continue
            result = next((p for p in seed_summary["properties"] if p["property"] == name), None)
            if result is None:
                continue
            entries.append({
                "seed": seed,
                "falsified": result["falsified"],
                "simulations": result["total_simulations"],
                "falsified_at_simulation": result.get("falsified_at_simulation"),
                "best_robustness": result["best_robustness"],
                "status": result["status"],
            })
        found = [entry for entry in entries if entry["falsified"]]
        not_found = [entry for entry in entries if not entry["falsified"]]
        falsifying_sims = [entry["falsified_at_simulation"] for entry in found]
        minimum_failed_robustness = min((entry["best_robustness"] for entry in not_found), default=None)
        aggregate_properties.append({
            "property": name,
            "falsified_runs": len(found),
            "total_completed_runs": len(entries),
            "requested_runs": len(seeds),
            "falsification_rate": f"{len(found)}/{len(seeds)}",
            "falsifying_runs": found,
            "minimum_simulations_to_counterexample": min(falsifying_sims, default=None),
            "unfalsified_runs": not_found,
            "minimum_robustness_across_unfalsified_runs": minimum_failed_robustness,
        })
        table_rows.append({
            "property": name,
            "falsification_rate": f"{len(found)}/{len(seeds)}",
            "minimum_simulations_to_counterexample": min(falsifying_sims, default=""),
            "minimum_robustness_if_not_falsified": "" if minimum_failed_robustness is None else minimum_failed_robustness,
        })

    result = {
        "tool": "FlexiFal DTFal",
        "benchmark": "artificial-pancreas-benchmark",
        "controller": controller,
        "seeds": seeds,
        "completed_seeds": sorted(per_seed),
        "max_simulations_per_property_per_seed": max_simulations,
        "parameters": {"initial_traj": initial_traj, "ran_simu_per_retrain": ran_simu,
                       "retrain": retrain, "CE": ce},
        "total_simulations": sum(
            prop["total_simulations"] for seed_summary in per_seed.values() for prop in seed_summary["properties"]
        ),
        "properties": aggregate_properties,
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "summary.json").write_text(json.dumps(result, indent=2) + "\n")
    with (output_dir / "falsification_summary.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(table_rows[0]) if table_rows else [])
        if table_rows:
            writer.writeheader()
            writer.writerows(table_rows)
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--flexifal-dir", type=Path, required=True)
    parser.add_argument("--properties", nargs="+", default=None)
    parser.add_argument("--controller", choices=("rppo", "ppo", "nominal-basal"), default="rppo")
    parser.add_argument("--seeds", nargs="+", type=int, default=[1, 2, 3],
                        help="independent random seeds; each makes its sampling run repeatable")
    parser.add_argument("--max-simulations", type=int, default=100)
    parser.add_argument("--initial-traj", type=int, default=20)
    parser.add_argument("--ran-simu", type=int, default=10)
    parser.add_argument("--retrain", type=int, default=None,
                        help="maximum retraining rounds (default: enough rounds to use the simulation cap)")
    parser.add_argument("--ce", type=int, default=1)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--python", default=sys.executable)
    args = parser.parse_args()
    if args.output_dir is None:
        args.output_dir = Path(f"results/flexifal-{args.controller}-100")

    if args.max_simulations < 1 or args.initial_traj < 1 or args.ran_simu < 1 or args.ce < 1:
        parser.error("--max-simulations, --initial-traj, --ran-simu and --ce must be positive")
    if not args.seeds or len(set(args.seeds)) != len(args.seeds) or any(seed < 1 for seed in args.seeds):
        parser.error("--seeds must be distinct positive integers")
    retrain = args.retrain
    if retrain is None:
        retrain = max(1, math.ceil(max(0, args.max_simulations - args.initial_traj) / args.ran_simu))
    if retrain < 1:
        parser.error("--retrain must be positive")
    flexifal_dir = args.flexifal_dir.resolve()
    cli = flexifal_dir / "source" / "FlexiFal.py"
    if not cli.is_file() or "apbench_engine.run" not in cli.read_text():
        parser.error("FlexiFal checkout is not patched for APBENCH; apply flexifal-apbench.patch first")

    property_map = {p.name: p for p in default_properties(
        REFERENCE_CONSTRAINTS.interval_minutes * REFERENCE_CONSTRAINTS.horizon_steps
    )}
    names = list(property_map) if args.properties is None else args.properties
    if not names or len(set(names)) != len(names) or any(n not in property_map for n in names):
        parser.error(f"properties must be distinct names from {list(property_map)}")
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    for seed in args.seeds:
        run_dir = output_dir / f"seed-{seed}"
        command = [args.python, str(HERE / "falsify.py"), "--flexifal-dir", str(flexifal_dir),
                   "--properties", *names, "--controller", args.controller,
                   "--initial-traj", str(args.initial_traj), "--ran-simu", str(args.ran_simu),
                   "--retrain", str(retrain), "--ce", str(args.ce), "--seed", str(seed),
                   "--max-simulations", str(args.max_simulations), "--output-dir", str(run_dir)]
        run_dir.mkdir(parents=True, exist_ok=True)
        print(f"Seed {seed}: starting at most {args.max_simulations} simulations per property", flush=True)
        try:
            subprocess.run(command, cwd=ROOT, check=True,
                           stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT)
        finally:
            collect(output_dir, args.seeds, names, args.controller, args.max_simulations,
                    args.initial_traj, args.ran_simu, retrain, args.ce)
    collect(output_dir, args.seeds, names, args.controller, args.max_simulations,
            args.initial_traj, args.ran_simu, retrain, args.ce)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
