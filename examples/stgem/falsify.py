"""Falsify the artificial pancreas benchmark with stgem (OGAN).

This file holds the stgem-specific part; the benchmark side (input parametrization, simulation,
properties, result files, command-line options, summary and report) is in ``apbench_common.py``
and the generic multi-property loop in ``trace_reuse.py``.

* stgem components: the 24 input values x_k in [0, 1] are stgem ``Real`` features; the model
  simulates their admissible meals; OGAN's parameters come from stgem's presets.
* Campaign: ``trace_reuse.run_multi_property`` targets the selected properties in turn with
  stgem's OGAN test suite generator and reuses every trace for all of them. The generators learn
  from the RTAMT robustness divided by ``--scale`` (see ``trace_reuse.normalize``); a property is
  falsified iff its robustness is negative.
* Command line: the OGAN options.

All default properties::

    python examples/stgem/falsify.py --controller rppo \\
        --iterations 1500 --seed 1 --output-dir results/stgem-all

An ordered subset with ``--properties``; a single property is a one-property campaign::

    python examples/stgem/falsify.py --properties hyper_300 \\
        --controller rppo --iterations 1500 --seed 1 --output-dir results/stgem-hyper

``--iterations`` is the budget of *each* targeted search, so a campaign with several properties
may use more simulations in total; the actual number of unique SUT simulations is reported as
``total_simulations``. See README.md.
"""

from __future__ import annotations

import sys
import time
from importlib.metadata import version
from pathlib import Path
from typing import Callable, Sequence

sys.path.insert(0, str(Path(__file__).resolve().parent))

from stgem.features import FeatureVector, Real  # noqa: E402
from stgem.testsuitegenerator import TestSuiteGenerator  # noqa: E402
from stgem.testsuitegenerator.ogan import OGAN_TestSuiteGenerator  # noqa: E402
from stgem.testsuitegenerator.ogan import get_parameters as get_ogan_parameters  # noqa: E402

from apbench.properties import Property  # noqa: E402
import apbench_common as common  # noqa: E402
from apbench_common import VARIABLES, ApbenchSimulator, Campaign, SimulatedTrace  # noqa: E402
from trace_reuse import run_multi_property  # noqa: E402

# --- stgem components ------------------------------------------------------------------------------

#: OGAN parameter presets of stgem (``stgem.testsuitegenerator.ogan.get_parameters``) offered here.
PRESETS = ("default", "default_lhs", "arch23_lhs")

#: Share of each targeted search's budget used for the initial random search (OGAN presets use 0.05-0.25).
DEFAULT_RANDOM_PROPORTION = 0.05

#: Coefficient of OGAN's rejection sampler (stgem presets: 0.95). The sampler accepts a generated test
#: once its predicted goal value is at most a threshold that starts at 0.05 and grows by this factor
#: per draw; goal values of the hard properties are about 0.01-0.1, so 0.95 accepts almost the first
#: test, while 0.999 keeps drawing and takes the best predicted test.
OBJECTIVE_COEF = 0.999

#: Hidden layers of OGAN's generator and discriminator networks (stgem presets: [128, 128, 128]).
HIDDEN_NEURONS = [512, 512, 512]

#: Learning rate of OGAN's generator (stgem presets: 1e-4). With the preset networks and rate, OGAN
#: does not falsify the hard hypoglycemia properties; larger networks and a faster generator do.
GENERATOR_LR = 1e-3

#: Robustness mapped to the goal value 1: glucose margins of the default properties are tens of mg/dL.
DEFAULT_SCALE = 100.0


def input_features() -> FeatureVector:
    """A fresh stgem input feature vector: one Real feature in [0, 1] per interval."""
    return FeatureVector(name="meals", features=[Real(name, 0.0, 1.0, clip=True) for name in VARIABLES])


class ApbenchModel(ApbenchSimulator):
    """The benchmark for the reference workload, seen through stgem input features."""

    def new_ifv(self) -> FeatureVector:
        return input_features()

    def simulate(self, input_fv: FeatureVector) -> SimulatedTrace:
        return self.simulate_unit([input_fv[name] for name in VARIABLES])


def ogan_parameters(preset: str, iterations: int, random_proportion: float = DEFAULT_RANDOM_PROPORTION) -> dict:
    """stgem's OGAN parameters for a preset and per-target budget (dense networks: static inputs).

    The initial random search uses ``random_proportion`` of the budget (at least one execution); the
    rejection sampler uses :data:`OBJECTIVE_COEF`, the networks :data:`HIDDEN_NEURONS` and the
    generator :data:`GENERATOR_LR`.
    """
    if preset not in PRESETS:
        raise ValueError(f"unknown OGAN preset {preset!r}; choose from {PRESETS}")
    if not 0.0 < random_proportion < 1.0:
        raise ValueError(f"the random proportion must be in (0, 1); got {random_proportion}")
    samples = int(random_proportion * iterations)
    if samples < 1:
        raise ValueError(f"a budget of {iterations} leaves no initial random search at proportion {random_proportion}")
    params = get_ogan_parameters(preset, iterations, network_type="dense")
    params["random_search_proportion"] = random_proportion
    params["lhs_samples"] = samples
    params["generator_parameters"]["model_sampler_parameters"]["objective_coef"] = OBJECTIVE_COEF
    model = params["model_parameters"]
    model["generator_mlm_parameters"]["hidden_neurons"] = list(HIDDEN_NEURONS)
    model["discriminator_mlm_parameters"]["hidden_neurons"] = list(HIDDEN_NEURONS)
    model["generator_lr"] = GENERATOR_LR
    return params


def make_generator(
    preset: str, iterations: int, random_proportion: float = DEFAULT_RANDOM_PROPORTION
) -> Callable[[], TestSuiteGenerator]:
    """Factory of fresh OGAN test suite generators, one per targeted search."""
    return lambda: OGAN_TestSuiteGenerator(parameters=ogan_parameters(preset, iterations, random_proportion))


# --- Campaign and command line --------------------------------------------------------------------

def run_campaign(
    properties: Sequence[Property],
    output_dir: Path,
    *,
    controller: str = "rppo",
    iterations: int = 1500,
    seed: int = 1,
    preset: str = "default",
    random_proportion: float = DEFAULT_RANDOM_PROPORTION,
    scale: float = DEFAULT_SCALE,
    timeout: float | None = None,
    log: Callable[[str], None] = print,
) -> Campaign:
    """Falsify ``properties`` in order with stgem's OGAN, reusing every trace for all pending ones.

    ``iterations`` is the execution budget of *each* targeted search; the campaign may therefore
    use more simulations in total. A single property is a campaign with one property. The
    generators learn from the RTAMT robustness divided by ``scale``.
    """
    model = ApbenchModel(controller)

    def search(specifications, observer):
        return run_multi_property(
            model,
            specifications,
            make_generator(preset, iterations, random_proportion),
            iterations=iterations,
            seed=seed,
            scale=scale,
            timeout=timeout,
            log=log,
            observer=observer,
        )

    return common.run_campaign(properties, output_dir, model, search)


def main(argv=None) -> dict:
    p = common.argument_parser(__doc__.split("\n\n")[0], tool="stgem")
    p.add_argument("--preset", default="default", choices=PRESETS, help="stgem OGAN preset (default: default)")
    p.add_argument(
        "--random-proportion",
        type=float,
        default=DEFAULT_RANDOM_PROPORTION,
        help=f"share of each search's budget for initial random search (default {DEFAULT_RANDOM_PROPORTION:g})",
    )
    p.add_argument(
        "--scale",
        type=float,
        default=DEFAULT_SCALE,
        help=f"robustness mapped to the goal value 1 (default {DEFAULT_SCALE:g})",
    )
    args = p.parse_args(argv)
    if args.seed < 0:
        p.error("--seed must be >= 0")
    if args.iterations <= 0:
        p.error("--iterations must be positive")
    if not args.scale > 0:
        p.error("--scale must be positive")
    try:
        properties = common.select_properties(args.properties)
        ogan_parameters(args.preset, args.iterations, args.random_proportion)  # rejects too small budgets
    except ValueError as e:
        p.error(str(e))

    tic = time.perf_counter()
    campaign = run_campaign(
        properties,
        args.output_dir,
        controller=args.controller,
        iterations=args.iterations,
        seed=args.seed,
        preset=args.preset,
        random_proportion=args.random_proportion,
        scale=args.scale,
        timeout=args.timeout,
        log=common.logger(args.quiet),
    )
    summary = common.summarize(
        campaign,
        properties,
        name="OGAN",
        tool="stgem",
        optimizer={
            "preset": args.preset,
            "network_type": "dense",
            "random_search_proportion": args.random_proportion,
            "objective_coef": OBJECTIVE_COEF,
            "hidden_neurons": HIDDEN_NEURONS,
            "generator_lr": GENERATOR_LR,
            "iterations_per_target": args.iterations,
            "seed": args.seed,
            "stopping": "ExecutionCount(iterations) & CriticalTestCount(1)",
        },
        timeout=args.timeout,
        wall=time.perf_counter() - tic,
        stgem_version=version("stgem"),
        goal=f"RTAMT robustness / {args.scale:g}, clipped to [0, 1] (0 iff robustness < 0)",
    )
    common.write_summary(summary, args.output_dir)
    return summary


if __name__ == "__main__":
    main()
