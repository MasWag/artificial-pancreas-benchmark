"""Benchmark side of the falsification example, independent of stgem.

This is the same code as in the Ψ-TaLiRo example (``examples/psy-taliro/falsify.py``):

* the admissible input parametrization: 24 values x_k in [0, 1] are mapped sequentially to meals
  m_k = x_k * u_k, where u_k is the remaining allowance of the reference workload
  (``apbench.admissibility.remaining_allowance``);
* one deterministic ``apbench.Benchmark`` simulation per input, and the benchmark's properties as
  specifications: a property is falsified iff its ``Property.robustness`` (RTAMT) is negative;
* the campaign around a search (result files ``runs.csv`` and counterexamples), property
  selection, the shared command-line options, ``summary.json`` and the printed report.

The search itself is a parameter: a function that falsifies the given specifications and notifies
an observer of every simulation (``trace_reuse.run_multi_property`` with a tool's generators).
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Sequence

from apbench import SIMGLUCOSE_REVISION, Benchmark, BenchmarkConfig, Trace
from apbench.admissibility import REFERENCE_CONSTRAINTS, InputConstraints, is_admissible, remaining_allowance
from apbench.properties import Property, default_properties, trace_signals

#: Names of the input variables, in input order.
VARIABLES = tuple(f"x{k:02d}" for k in range(REFERENCE_CONSTRAINTS.horizon_steps))

#: Length of the simulated trace in minutes.
HORIZON = REFERENCE_CONSTRAINTS.interval_minutes * REFERENCE_CONSTRAINTS.horizon_steps

PARAMETRIZATION = (
    "24 variables x_k in [0, 1] (clipped to [0, 1]); meals are built sequentially as "
    "m_k = x_k * u_k with u_k = min(80, 120 - sum(m[max(0,k-3):k]), 300 - sum(m[:k])) computed "
    "exactly and rounded down (apbench.admissibility.remaining_allowance); every sequence is "
    "admissible. This changes the search geometry and is not the random baseline's input distribution."
)


def meals_from_unit(x: Sequence[float], constraints: InputConstraints = REFERENCE_CONSTRAINTS) -> list[float]:
    """Map input values in [0, 1] to an admissible meal sequence (grams)."""
    values = [float(v) for v in x]
    if len(values) != constraints.horizon_steps:
        raise ValueError(f"expected {constraints.horizon_steps} variables, got {len(values)}")
    if not all(math.isfinite(v) for v in values):
        raise ValueError(f"non-finite input variable in {values}")
    meals: list[float] = []
    for v in values:
        meals.append(min(1.0, max(0.0, v)) * remaining_allowance(meals, constraints))
    if not is_admissible(meals, constraints):
        raise AssertionError(f"parametrization produced an inadmissible sequence {meals}")
    return meals


@dataclass(frozen=True)
class SimulatedTrace:
    """One simulation: its admissible meals, the full trace and its RTAMT signals."""

    meals: list[float]
    trace: Trace
    signals: dict[str, Any]


class ApbenchSimulator:
    """The benchmark for the reference workload, counting simulations and simulated minutes."""

    def __init__(self, controller: str = "rppo"):
        self.config = BenchmarkConfig(controller=controller)
        self.benchmark = Benchmark(self.config)
        self.simulations = 0
        self.simulated_minutes = 0.0

    def simulate_unit(self, x: Sequence[float]) -> SimulatedTrace:
        """Simulate the meals of input values ``x`` in [0, 1] (see :func:`meals_from_unit`)."""
        meals = meals_from_unit(x)
        trace = self.benchmark.simulate(meals)
        self.simulations += 1
        self.simulated_minutes += trace.duration_minutes
        return SimulatedTrace(meals, trace, trace_signals(trace))


def property_specification(prop: Property) -> Callable[[SimulatedTrace], float]:
    """A benchmark property as a campaign specification: the benchmark's RTAMT robustness."""
    return lambda sim: float(prop.robustness(sim.signals))


def select_properties(props: list[str] | None) -> list[Property]:
    """The default properties named in ``props`` (in that order), or all of them if ``props`` is None."""
    defaults = {p.name: p for p in default_properties(HORIZON)}
    names = list(defaults) if props is None else props
    unknown = [n for n in names if n not in defaults]
    if unknown or len(set(names)) != len(names) or not names:
        raise ValueError(f"select distinct default properties {list(defaults)}; got {names}")
    return [defaults[n] for n in names]


class ResultWriter:
    """Observer writing ``runs.csv`` and the first counterexample of each property.

    ``runs.csv`` is written one row per simulation, so a campaign that is interrupted keeps what
    it simulated; a counterexample is saved from the falsifying trace itself, without simulating
    it again.
    """

    def __init__(self, output_dir: Path, names: list[str]):
        self.dir = Path(output_dir)
        (self.dir / "counterexamples").mkdir(parents=True, exist_ok=True)
        self.names = names
        self.counterexamples: dict[str, str] = {}
        self.file = open(self.dir / "runs.csv", "w", newline="")
        self.writer = csv.writer(self.file)
        self.writer.writerow(["simulation", "target", "meals", *names])

    def __call__(self, simulation: int, target: str, sim: SimulatedTrace, costs: dict[str, float], new: list) -> None:
        self.writer.writerow(
            [
                simulation,
                target,
                " ".join(repr(m) for m in sim.meals),
                *(repr(costs[n]) if n in costs else "" for n in self.names),
            ]
        )
        self.file.flush()
        for record in new:
            prefix = self.dir / "counterexamples" / record.name
            sim.trace.save(prefix)  # the already simulated trace: no extra simulation
            with open(f"{prefix}_meals.json", "w") as f:
                json.dump(
                    {
                        "property": record.name,
                        "simulation": simulation,
                        "robustness": record.falsifying_cost,
                        "via": record.via,
                        "admissible": is_admissible(sim.meals),
                        "meals": sim.meals,
                    },
                    f,
                    indent=1,
                )
            self.counterexamples[record.name] = f"counterexamples/{record.name}_meals.json"

    def close(self) -> None:
        self.file.close()


@dataclass
class Campaign:
    """A finished campaign: the search summary, the simulator and the saved counterexamples."""

    summary: Any  # trace_reuse.Summary
    model: ApbenchSimulator
    counterexamples: dict[str, str]


#: A search: (specifications as (name, formula, specification) tuples, observer) -> trace_reuse.Summary.
Search = Callable[[list, ResultWriter], Any]


def run_campaign(
    properties: Sequence[Property], output_dir: Path, model: ApbenchSimulator, search: Search
) -> Campaign:
    """Falsify ``properties`` with ``search``, writing ``runs.csv`` and the counterexamples to ``output_dir``."""
    names = [p.name for p in properties]
    if len(set(names)) != len(names):
        raise ValueError(f"duplicate property names in {names}")
    writer = ResultWriter(output_dir, names)
    try:
        summary = search([(p.name, p.formula, property_specification(p)) for p in properties], writer)
    finally:
        writer.close()
    return Campaign(summary, model, writer.counterexamples)


def summarize(
    campaign: Campaign,
    properties: Sequence[Property],
    *,
    name: str,
    tool: str,
    optimizer: dict,
    timeout: float | None,
    wall: float,
    **extra,
) -> dict:
    """``summary.json`` of a campaign that used the optimizer ``name`` of ``tool``.

    ``optimizer`` holds the optimizer settings and ``extra`` any further tool-specific entries.
    """
    s, model = campaign.summary, campaign.model
    return {
        "method": f"{tool} {name} falsification with trace reuse across selected properties",
        "selected_properties": [p.name for p in properties],
        "config": model.config.describe(),
        "simglucose_revision": SIMGLUCOSE_REVISION,
        "optimizer": {"name": name, **optimizer},
        **extra,
        "verdict": "RTAMT robustness < 0 (apbench.properties)",
        "timeout_s": timeout,
        "input_constraints": REFERENCE_CONSTRAINTS.describe(),
        "parametrization": PARAMETRIZATION,
        "total_simulations": s.simulations,
        "total_simulated_minutes": model.simulated_minutes,
        "campaign_elapsed_s": s.elapsed,
        "wall_clock_s": wall,
        "status": s.status,
        "properties": [
            {
                "name": r.name,
                "formula": r.formula,
                "falsified": r.falsified,
                "best_robustness": r.best_cost if math.isfinite(r.best_cost) else None,  # None: never monitored
                "first_falsification_simulation": r.falsified_at_sim,
                "first_falsification_time_s": r.falsified_at_time,
                "falsifying_robustness": r.falsifying_cost,
                "via": r.via,
                "target_simulations": r.target_sims,
                "target_elapsed_s": r.target_elapsed,
                "target_status": r.target_status,
                "counterexample": campaign.counterexamples.get(r.name),
            }
            for r in s.records
        ],
    }


# --- Command line ----------------------------------------------------------------------------------

def argument_parser(description: str, tool: str) -> argparse.ArgumentParser:
    """A parser with the options shared by the examples; a tool adds its own optimizer options."""
    p = argparse.ArgumentParser(description=description)
    p.add_argument("--properties", nargs="+", help="default properties to falsify, in order (default: all)")
    p.add_argument("--controller", default="rppo", choices=["rppo", "ppo", "nominal-basal"])
    p.add_argument("--iterations", type=int, default=1500, help="simulations per targeted property (default 1500)")
    p.add_argument("--seed", type=int, default=1, help=f"{tool} seed, used for every targeted search")
    p.add_argument("--timeout", type=float, default=None, help="optional campaign-wide timeout in seconds")
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--quiet", action="store_true")
    return p


def logger(quiet: bool) -> Callable[[str], None]:
    return (lambda _: None) if quiet else (lambda m: print(m, flush=True))


def write_summary(summary: dict, output_dir: Path) -> None:
    """Write ``summary.json`` and print the report."""
    with open(Path(output_dir) / "summary.json", "w") as f:
        json.dump(summary, f, indent=1)
    print_report(summary)


def print_report(summary: dict) -> None:
    """Print the per-property table and the campaign status of a ``summary.json`` dictionary."""
    print(f"{'property':30s} {'best robustness':>16s} falsified  first-sim  via     target-sims status")
    for r in summary["properties"]:
        print(
            f"{r['name']:30s} {'-' if r['best_robustness'] is None else format(r['best_robustness'], '.3f'):>16s} "
            f"{str(r['falsified']):10s} "
            f"{str(r['first_falsification_simulation'] or '-'):10s} {str(r['via'] or '-'):7s} "
            f"{r['target_simulations']:11d} {r['target_status']}"
        )
    print(
        f"status {summary['status']}: {summary['total_simulations']} simulations, "
        f"{summary['total_simulated_minutes'] / 60:.0f} simulated hours, {summary['wall_clock_s']:.1f} s wall clock"
    )
