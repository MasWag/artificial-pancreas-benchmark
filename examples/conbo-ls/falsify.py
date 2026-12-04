"""Falsify the artificial pancreas benchmark with ConBO-LS (native multi-property falsification elimination).

The file is organized in reading order:

* Benchmark side: 24 optimization variables x_k in [0, 1] are mapped sequentially to admissible
  meals m_k = x_k * u_k (``adapter.meals_from_unit``, the Psy-TaLiRo example's parametrization);
  each ConBO evaluation runs one deterministic ``apbench.Benchmark`` simulation; the robustness of
  a property is exactly its ``Property.robustness`` (RTAMT) on that trace.
* Campaign: ``adapter.run_conbo`` runs upstream ``LSemiBOOptimizer(method="falsification_elimination")``
  through psy-taliro 1.0.0b9's native ``staliro`` driver; ``ResultWriter`` writes ``runs.csv``,
  the counterexamples and an up-to-date ``summary.json`` after every new falsification.
* Command line: property selection, ConBO parameters, ``summary.json`` and the printed table.

See README.md for usage.
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import math
import platform
import sys
import time
from dataclasses import dataclass
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any, Callable, Sequence

sys.path.insert(0, str(Path(__file__).resolve().parent))

from adapter import (  # noqa: E402  (adapter must be imported before ConBO)
    CONBO_REVISION,
    PARAMETRIZATION,
    RUNNING,
    Campaign,
    ConBOConfig,
    Deadline,
    Outcome,
    PropertyRecord,
    Simulation,
    console,
    run_conbo,
)
from gpr import ARCHCOMP_REVISION, BACKENDS, make_gpr  # noqa: E402

from apbench import SIMGLUCOSE_REVISION, Benchmark, BenchmarkConfig, Trace  # noqa: E402
from apbench.admissibility import REFERENCE_CONSTRAINTS, is_admissible  # noqa: E402
from apbench.properties import Property, default_properties, trace_signals  # noqa: E402

METHOD = "ConBO-LS (LSemiBOOptimizer, falsification_elimination) via psy-taliro 1.0.0b9's staliro driver"

VERSIONED_PACKAGES = (
    "lsemibo", "psy-taliro", "partx", "botorch", "gpytorch", "linear-operator", "scikit-learn", "scipy",
    "numpy", "torch", "stable-baselines3", "sb3-contrib", "rtamt", "simglucose",
)  # fmt: skip


@dataclass(frozen=True)
class SimulatedTrace:
    """One benchmark simulation: the full trace and its RTAMT signals."""

    trace: Trace
    signals: dict[str, Any]


def benchmark_simulator(controller: str) -> tuple[BenchmarkConfig, Callable[[list[float]], SimulatedTrace]]:
    config = BenchmarkConfig(controller=controller)
    bench = Benchmark(config)

    def simulate(meals: list[float]) -> SimulatedTrace:
        trace = bench.simulate(meals)
        return SimulatedTrace(trace, trace_signals(trace))

    return config, simulate


def property_record(prop: Property) -> PropertyRecord:
    return PropertyRecord(prop.name, prop.formula, lambda sim: prop.robustness(sim.signals))


# --- Result files ----------------------------------------------------------------------------------


class ResultWriter:
    """Observer writing ``runs.csv``, the first counterexample of each property and ``summary.json``."""

    def __init__(self, output_dir: Path, names: list[str], controller: str, write_summary: Callable[[str], None]):
        self.dir = Path(output_dir)
        (self.dir / "counterexamples").mkdir(parents=True, exist_ok=True)
        self.names = names
        self.controller = controller
        self.write_summary = write_summary
        self.counterexamples: dict[str, str] = {}
        self.file = open(self.dir / "runs.csv", "w", newline="")
        self.writer = csv.writer(self.file)
        self.writer.writerow(["simulation", "phase", "active", "meals", *names])

    def __call__(self, sim: Simulation, robustness: dict[str, float], new: list[PropertyRecord]) -> None:
        self.writer.writerow(
            [
                sim.number,
                sim.phase,
                len(robustness),
                " ".join(repr(m) for m in sim.meals),
                *(repr(robustness[n]) if n in robustness else "" for n in self.names),
            ]
        )
        self.file.flush()
        for record in new:
            prefix = self.dir / "counterexamples" / record.name
            sim.value.trace.save(prefix)  # the already simulated trace: no extra SUT simulation
            with open(f"{prefix}_meals.json", "w") as f:
                json.dump(
                    {
                        "property": record.name,
                        "controller": self.controller,
                        "simulation": sim.number,
                        "robustness": record.falsifying_robustness,
                        "admissible": is_admissible(sim.meals),
                        "meals": sim.meals,
                    },
                    f,
                    indent=1,
                )
            self.counterexamples[record.name] = f"counterexamples/{record.name}_meals.json"
        if new:
            self.write_summary(RUNNING)

    def close(self) -> None:
        self.file.close()


def versions() -> dict[str, str | None]:
    out: dict[str, str | None] = {"python": platform.python_version()}
    for name in VERSIONED_PACKAGES:
        try:
            out[name] = version(name)
        except PackageNotFoundError:
            out[name] = None
    return out


def summarize(
    *,
    status: str,
    records: list[PropertyRecord],
    campaign: Campaign,
    writer: ResultWriter,
    simulated_minutes: float,
    config: BenchmarkConfig,
    conbo: ConBOConfig,
    gpr: str,
    seed: int,
    timeout: float | None,
    wall: float,
    error: str | None = None,
) -> dict:
    return {
        "method": METHOD,
        "selected_properties": [r.name for r in records],
        "config": config.describe(),
        "simglucose_revision": SIMGLUCOSE_REVISION,
        "conbo": {
            "revision": CONBO_REVISION,
            "parameters_from": ARCHCOMP_REVISION + " ConBOExp/benchmarks/*/run_*.py",
            **conbo.__dict__,
            "gpr": gpr,
            "classifier": "lsemibo InternalClassifier (unused by falsification_elimination)",
            "seed": seed,
        },
        "versions": versions(),
        "max_simulations": conbo.max_budget,
        "timeout_s": timeout,
        "input_constraints": REFERENCE_CONSTRAINTS.describe(),
        "parametrization": PARAMETRIZATION,
        "total_simulations": campaign.simulations,
        "total_simulated_minutes": simulated_minutes,
        "campaign_elapsed_s": campaign.elapsed(),
        "wall_clock_s": wall,
        "status": status,
        "error": error,
        "properties": [
            {
                "name": r.name,
                "formula": r.formula,
                "falsified": r.falsified,
                "best_robustness": r.best if math.isfinite(r.best) else None,  # None: never monitored
                "first_falsification_simulation": r.falsified_at_sim,
                "first_falsification_time_s": r.falsified_at_time,
                "falsifying_robustness": r.falsifying_robustness,
                "meals": r.meals,
                "counterexample": writer.counterexamples.get(r.name),
            }
            for r in records
        ],
    }


# --- Campaign --------------------------------------------------------------------------------------


@dataclass
class Result:
    outcome: Outcome
    summary: dict


def run_campaign(
    properties: Sequence[Property],
    output_dir: Path,
    *,
    controller: str = "rppo",
    seed: int = 1,
    conbo: ConBOConfig = ConBOConfig(),
    gpr: str = "archcomp-cpu",
    timeout: float | None = None,
    log: Callable[[str], None] = print,
    simulator: tuple[BenchmarkConfig, Callable[[list[float]], Any]] | None = None,
) -> Result:
    """Falsify ``properties`` with native ConBO-LS and write the result files to ``output_dir``."""
    names = [p.name for p in properties]
    if len(set(names)) != len(names) or not names:
        raise ValueError(f"select distinct properties; got {names}")
    conbo.validate()
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    tic = time.perf_counter()
    config, simulate_trace = simulator if simulator is not None else benchmark_simulator(controller)
    records = [property_record(p) for p in properties]
    simulated_minutes = [0.0]

    def simulate(meals: list[float]):
        result = simulate_trace(meals)
        simulated_minutes[0] += result.trace.duration_minutes  # also counts a simulation ending after the deadline
        return result

    start = time.perf_counter()
    deadline = Deadline(None if timeout is None else start + timeout)
    campaign = Campaign(
        records=records,
        simulate=simulate,
        max_simulations=conbo.max_budget,
        initial_samples=conbo.is_budget,
        deadline=deadline,
        start=start,
        log=log,
    )

    def write_summary(status: str, error: str | None = None) -> dict:
        summary = summarize(
            status=status, records=records, campaign=campaign, writer=writer, simulated_minutes=simulated_minutes[0],
            config=config, conbo=conbo,
            gpr=gpr, seed=seed, timeout=timeout, wall=time.perf_counter() - tic, error=error,
        )  # fmt: skip
        tmp = output_dir / "summary.json.tmp"
        tmp.write_text(json.dumps(summary, indent=1))
        tmp.replace(output_dir / "summary.json")
        return summary

    writer = ResultWriter(output_dir, names, config.describe()["controller"], write_summary)
    campaign.observer = writer
    try:
        write_summary(RUNNING)
        with open(output_dir / "conbo.log", "w") as conbo_log:
            outcome = run_conbo(campaign, conbo, make_gpr(gpr, deadline), seed=seed, conbo_log=conbo_log)
    finally:
        writer.close()
    if outcome.error:
        log(outcome.error)
    return Result(outcome, write_summary(outcome.status, outcome.error))


# --- Command line ----------------------------------------------------------------------------------


def select_properties(props: list[str] | None) -> list[Property]:
    """The default properties named in ``props`` (in that order), or all of them if ``props`` is None."""
    defaults = {p.name: p for p in default_properties(REFERENCE_CONSTRAINTS.interval_minutes * REFERENCE_CONSTRAINTS.horizon_steps)}
    names = list(defaults) if props is None else props
    unknown = [n for n in names if n not in defaults]
    if unknown or len(set(names)) != len(names) or not names:
        raise ValueError(f"select distinct default properties {list(defaults)}; got {names}")
    return [defaults[n] for n in names]


def main(argv=None) -> dict:
    d = ConBOConfig()
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--properties", nargs="+", help="default properties to falsify (default: all)")
    p.add_argument("--controller", default=BenchmarkConfig.controller, choices=["rppo", "ppo", "nominal-basal"])
    p.add_argument("--seed", type=int, default=1, help="seed of ConBO, psy-taliro, numpy's global and torch's generators")
    p.add_argument("--max-budget", type=int, default=d.max_budget,
                   help=f"SUT simulations for the whole campaign, including the initial design (default {d.max_budget})")
    p.add_argument("--initial-budget", type=int, default=d.is_budget,
                   help=f"Latin-hypercube initial samples, ConBO's is_budget (default {d.is_budget})")
    p.add_argument("--cs-budget", type=int, default=d.cs_budget, help=f"samples to rank properties (default {d.cs_budget})")
    p.add_argument("--top-k", type=int, default=d.top_k, help=f"properties paired per iteration (default {d.top_k})")
    p.add_argument("--R", type=int, default=d.R, help=f"ConBO's R (default {d.R})")
    p.add_argument("--M", type=int, default=d.M, help=f"ConBO's M (default {d.M})")
    p.add_argument("--gpr", default="archcomp-cpu", choices=BACKENDS, help="GP surrogate (default archcomp-cpu)")
    p.add_argument("--timeout", type=float, default=None, help="optional campaign-wide timeout in seconds")
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--quiet", action="store_true")
    args = p.parse_args(argv)  # fmt: skip
    if not 0 <= args.seed < 2**32:
        p.error("--seed must be in [0, 2**32)")
    if args.timeout is not None and args.timeout <= 0:
        p.error("--timeout must be positive")
    conbo = ConBOConfig(is_budget=args.initial_budget, max_budget=args.max_budget, cs_budget=args.cs_budget,
                        top_k=args.top_k, R=args.R, M=args.M)  # fmt: skip
    try:
        conbo.validate()
        properties = select_properties(args.properties)
    except ValueError as e:
        p.error(str(e))

    logging.getLogger("simglucose").setLevel(logging.WARNING)
    log = (lambda _: None) if args.quiet else console()
    result = run_campaign(
        properties, args.output_dir, controller=args.controller, seed=args.seed, conbo=conbo,
        gpr=args.gpr, timeout=args.timeout, log=log,
    )  # fmt: skip
    summary = result.summary

    print(f"{'property':30s} {'best robustness':>16s} falsified  first-sim  first-time")
    for r in summary["properties"]:
        print(
            f"{r['name']:30s} {'-' if r['best_robustness'] is None else format(r['best_robustness'], '.3f'):>16s} "
            f"{str(r['falsified']):10s} {str(r['first_falsification_simulation'] or '-'):10s} "
            f"{'-' if r['first_falsification_time_s'] is None else format(r['first_falsification_time_s'], '.1f') + ' s'}"
        )
    print(
        f"status {summary['status']}: {summary['total_simulations']} simulations, "
        f"{summary['total_simulated_minutes'] / 60:.0f} simulated hours, {summary['wall_clock_s']:.1f} s wall clock"
    )
    if result.outcome.error:
        sys.exit(1)
    return summary


if __name__ == "__main__":
    main()
