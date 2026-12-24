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
import traceback
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any, TextIO

sys.path.insert(0, str(Path(__file__).resolve().parent))

from adapter import (
    CONBO_REVISION,
    ERROR,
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
    validate_seed,
)
from gpr import ARCHCOMP_REVISION, BACKENDS, check_backend, make_gpr

from apbench import SIMGLUCOSE_REVISION, Benchmark, BenchmarkConfig, Trace
from apbench.admissibility import REFERENCE_CONSTRAINTS, is_admissible
from apbench.properties import Property, default_properties, trace_signals

METHOD = "ConBO-LS (LSemiBOOptimizer, falsification_elimination) via psy-taliro 1.0.0b9's staliro driver"
DEFAULT_CONBO = ConBOConfig()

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
    return config, trace_simulator(config)


def trace_simulator(config: BenchmarkConfig) -> Callable[[list[float]], SimulatedTrace]:
    """Build the benchmark for ``config`` (loading the controller checkpoint) and its simulate function."""
    bench = Benchmark(config)

    def simulate(meals: list[float]) -> SimulatedTrace:
        trace = bench.simulate(meals)
        return SimulatedTrace(trace, trace_signals(trace))

    return simulate


def validate_timeout(timeout: float | None) -> None:
    if timeout is not None and not (math.isfinite(timeout) and timeout > 0):
        raise ValueError(f"timeout must be finite and positive, got {timeout}")


def property_record(prop: Property) -> PropertyRecord:
    return PropertyRecord(prop.name, prop.formula, lambda sim: prop.robustness(sim.signals))


# --- Result files ----------------------------------------------------------------------------------


class ResultWriter:
    """Observer writing ``runs.csv``, the first counterexample of each property and ``summary.json``."""

    def __init__(
        self, output_dir: Path, runs: TextIO, names: list[str], controller: str, write_summary: Callable[[str], None]
    ):
        self.dir = Path(output_dir)
        (self.dir / "counterexamples").mkdir(parents=True, exist_ok=True)
        self.names = names
        self.controller = controller
        self.write_summary = write_summary
        self.counterexamples: dict[str, str] = {}
        self.file = runs
        self.writer = csv.writer(runs)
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
    conbo: ConBOConfig = DEFAULT_CONBO,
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
    validate_seed(seed)
    validate_timeout(timeout)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    tic = time.perf_counter()
    config = simulator[0] if simulator is not None else BenchmarkConfig(controller=controller)
    setup_error: str | None = None
    try:  # loads the controller checkpoint; done before the campaign clock starts
        simulate_trace = simulator[1] if simulator is not None else trace_simulator(config)
    except Exception:  # noqa: BLE001 - preserve checkpoint and simulator errors in the summary
        setup_error = traceback.format_exc()
    records = [property_record(p) for p in properties]
    simulated_minutes = 0.0

    def simulate(meals: list[float]):
        nonlocal simulated_minutes
        result = simulate_trace(meals)
        simulated_minutes += result.trace.duration_minutes  # also counts a simulation ending after the deadline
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
            status=status, records=records, campaign=campaign, writer=writer, simulated_minutes=simulated_minutes,
            config=config, conbo=conbo,
            gpr=gpr, seed=seed, timeout=timeout, wall=time.perf_counter() - tic, error=error,
        )  # fmt: skip
        tmp = output_dir / "summary.json.tmp"
        tmp.write_text(json.dumps(summary, indent=1))
        tmp.replace(output_dir / "summary.json")
        return summary

    with open(output_dir / "runs.csv", "w", newline="") as runs, open(output_dir / "conbo.log", "w") as conbo_log:
        writer = ResultWriter(output_dir, runs, names, config.describe()["controller"], write_summary)
        campaign.observer = writer
        write_summary(RUNNING)
        if setup_error is None:
            try:
                gpr_model = make_gpr(gpr, deadline)
            except Exception:  # noqa: BLE001 - preserve surrogate setup errors in the summary
                setup_error = traceback.format_exc()
            else:
                outcome = run_conbo(campaign, conbo, gpr_model, seed=seed, conbo_log=conbo_log)
        if setup_error is not None:
            outcome = Outcome(ERROR, campaign.simulations, campaign.elapsed(), setup_error, records)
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
    d = DEFAULT_CONBO
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--properties", nargs="+", help="default properties to falsify (default: all)")
    p.add_argument("--controller", default=BenchmarkConfig.controller, choices=["rppo", "ppo", "nominal-basal"])
    p.add_argument("--seed", type=int, default=1, help="seed (>= 1) of ConBO, psy-taliro, numpy's global and torch's generators")
    p.add_argument("--max-budget", type=int, default=d.max_budget,
                   help=f"SUT simulations for the whole campaign, including the initial design (default {d.max_budget})")
    p.add_argument("--initial-budget", type=int, default=d.is_budget,
                   help=f"Latin-hypercube initial samples, ConBO's is_budget (default {d.is_budget})")
    p.add_argument("--cs-budget", type=int, default=d.cs_budget, help=f"samples to rank properties (default {d.cs_budget})")
    p.add_argument("--top-k", type=int, default=d.top_k, help=f"properties paired per iteration, >= 2 (default {d.top_k})")
    p.add_argument("--R", type=int, default=d.R, help=f"ConBO's R (default {d.R})")
    p.add_argument("--M", type=int, default=d.M, help=f"ConBO's M (default {d.M})")
    p.add_argument("--gpr", default="archcomp-cpu", choices=BACKENDS, help="GP surrogate (default archcomp-cpu)")
    p.add_argument("--timeout", type=float, default=None, help="optional campaign-wide timeout in seconds (finite, > 0)")
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--quiet", action="store_true")
    args = p.parse_args(argv)  # fmt: skip
    conbo = ConBOConfig(is_budget=args.initial_budget, max_budget=args.max_budget, cs_budget=args.cs_budget,
                        top_k=args.top_k, R=args.R, M=args.M)  # fmt: skip
    try:
        validate_seed(args.seed)
        validate_timeout(args.timeout)
        conbo.validate()
        properties = select_properties(args.properties)
        check_backend(args.gpr)
    except (ValueError, RuntimeError, FileNotFoundError) as e:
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
            f"{r['falsified']!s:10s} {r['first_falsification_simulation'] or '-'!s:10s} "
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
