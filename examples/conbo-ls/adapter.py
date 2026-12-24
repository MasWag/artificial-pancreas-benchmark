"""Run upstream ConBO-LS (``lsemibo.LSemiBOOptimizer``) natively on a meal-input system.

This module is the benchmark-independent glue between ConBO and a system under test (SUT) that
maps an admissible meal sequence to a trace. It does not change ConBO's search; it supplies the
three objects that ConBO's native psy-taliro 1.0.0b9 pipeline expects, exactly as the ARCH-COMP
2024 scripts do with their Simulink models::

    staliro(model, specification, LSemiBOOptimizer(method="falsification_elimination", ...), options)

* ``SutModel`` (a psy-taliro ``Model``) maps the 24 optimization variables to an admissible meal
  sequence and runs **one** SUT simulation per ConBO evaluation.
* ``PropertyRequirement`` (a ConBO ``Requirement``) holds one ``PropertyComponent`` per selected
  property. Its inherited, unchanged ``evaluate`` monitors every not-yet-falsified property on
  that one trace; a component is falsified iff its robustness is strictly negative, after which
  ConBO no longer monitors it and drops it from its surrogate models (falsification elimination).
* The GP surrogate is passed in by the caller (see ``gpr.py``).

``Campaign`` (with ``gpr.DeadlineGPR``) enforces the budget, the timeout and the early stop,
which ConBO lacks, by raising ``CampaignStop`` inside the native run.
"""

from __future__ import annotations

import contextlib
import math
import sys
import time
import traceback
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np


def _restore_numpy1_aliases() -> None:
    """Re-add the numpy-1 aliases removed in numpy 2.0 that ConBO/psy-taliro still reference."""
    if not hasattr(np, "alltrue"):
        np.alltrue = np.all  # lsemibo.sampling: input validation of every LHS/uniform sample
    if not hasattr(np, "float_"):
        np.float_ = np.float64  # lsemibo.coreAlgorithm.specification: evaluated type annotation


_restore_numpy1_aliases()

from lsemibo.classifierInterface import InternalClassifier
from lsemibo.coreAlgorithm import LSemiBOOptimizer
from lsemibo.coreAlgorithm.specification import Requirement
from staliro.core.model import ExtraResult, Model
from staliro.core.model import Trace as StaliroTrace
from staliro.options import Options
from staliro.staliro import staliro

from apbench.admissibility import REFERENCE_CONSTRAINTS, InputConstraints, is_admissible, remaining_allowance

#: ConBO source revision (installed by requirements.txt), as pinned by ARCH-COMP 2024.
CONBO_REVISION = "cpslab-asu/ConBO@532c4cd033dc373bf81b6505ea3389e7a4860b22"

ALL_FALSIFIED = "ALL_FALSIFIED"
BUDGET_EXHAUSTED = "BUDGET_EXHAUSTED"
TIMEOUT = "TIMEOUT"
ERROR = "ERROR"
RUNNING = "RUNNING"


# --- Input parametrization -------------------------------------------------------------------------

PARAMETRIZATION = (
    "24 static variables x_k in [0, 1] (clipped to [0, 1]); meals are built sequentially as "
    "m_k = x_k * u_k with u_k = min(80, 120 - sum(m[max(0,k-3):k]), 300 - sum(m[:k])) computed "
    "exactly and rounded down (apbench.admissibility.remaining_allowance); every sequence is "
    "admissible. Same parametrization as the Psy-TaLiRo example."
)


def meals_from_unit(x: Sequence[float], constraints: InputConstraints = REFERENCE_CONSTRAINTS) -> list[float]:
    """Map optimization variables in [0, 1] to an admissible meal sequence (grams).

    Identical to ``meals_from_unit`` of the Psy-TaLiRo example, which cannot be imported here
    because that module imports psy-taliro 3.2.0.
    """
    values = [float(v) for v in x]
    if len(values) != constraints.horizon_steps:
        raise ValueError(f"expected {constraints.horizon_steps} variables, got {len(values)}")
    if not all(math.isfinite(v) for v in values):
        raise ValueError(f"non-finite optimization variable in {values}")
    meals: list[float] = []
    for v in values:
        meals.append(min(1.0, max(0.0, v)) * remaining_allowance(meals, constraints))
    if not is_admissible(meals, constraints):
        raise AssertionError(f"parametrization produced an inadmissible sequence {meals}")
    return meals


# --- Native ConBO-LS configuration -----------------------------------------------------------------


@dataclass(frozen=True)
class ConBOConfig:
    """Parameters of ``LSemiBOOptimizer``; defaults from the ARCH-COMP 2024 ConBO scripts.

    ``max_budget`` is ConBO's total number of evaluations (= SUT simulations), including the
    ``is_budget`` initial Latin-hypercube samples. See README.md for the provenance of each value.
    """

    method: str = "falsification_elimination"
    is_budget: int = 100
    max_budget: int = 1500
    cs_budget: int = 1000
    top_k: int = 3
    classified_sample_bias: float = 0.8
    R: int = 10
    M: int = 500
    is_type: str = "lhs_sampling"
    cs_type: str = "lhs_sampling"
    pi_type: str = "lhs_sampling"

    def validate(self) -> None:
        if self.method != "falsification_elimination":
            raise ValueError("only ConBO-LS's falsification_elimination method is supported")
        if not 0 < self.is_budget <= self.max_budget:
            raise ValueError(f"need 0 < is_budget <= max_budget, got {self.is_budget}, {self.max_budget}")
        if self.top_k < 2:
            raise ValueError(f"top_k must be >= 2 (ConBO-LS pairs the chosen properties), got {self.top_k}")
        for name in ("cs_budget", "R", "M"):
            if getattr(self, name) <= 0:
                raise ValueError(f"{name} must be positive")


def validate_seed(seed: int) -> None:
    """psy-taliro requires a positive seed and numpy's global generator one below 2**32."""
    if not 0 < seed < 2**32:
        raise ValueError(f"seed must be in [1, 2**32), got {seed}")


# --- Campaign state --------------------------------------------------------------------------------


class CampaignStop(Exception):
    """Raised inside the native ConBO run to end it with ``status``."""

    def __init__(self, status: str):
        super().__init__(status)
        self.status = status


@dataclass(frozen=True)
class Deadline:
    """Campaign-wide wall-clock deadline; small and immutable, so ConBO's deep copies share it."""

    at: float | None
    clock: Callable[[], float] = time.perf_counter

    def check(self) -> None:
        if self.at is not None and self.clock() >= self.at:
            raise CampaignStop(TIMEOUT)


@dataclass
class PropertyRecord:
    """Outcome of one selected property; ``robustness(sim)`` evaluates it on a simulation."""

    name: str
    formula: str
    robustness: Callable[[Any], float]
    best: float = math.inf
    falsified_at_sim: int | None = None
    falsified_at_time: float | None = None
    falsifying_robustness: float | None = None
    meals: list[float] | None = None

    @property
    def falsified(self) -> bool:
        return self.falsified_at_sim is not None


@dataclass
class Simulation:
    """One concrete SUT simulation: its number, admissible meals and the simulator's result."""

    number: int
    phase: str  # "initial" (ConBO's Latin-hypercube design) or "bo"
    meals: list[float]
    value: Any


#: ``observer(sim, robustness, newly_falsified)``: called once per counted simulation with the
#: robustness of every property monitored on it (falsified properties are not monitored; none if
#: the simulation was never monitored) and the records falsified for the first time by it.
Observer = Callable[[Simulation, dict[str, float], list[PropertyRecord]], None]


@dataclass
class Campaign:
    """Shared state of one ConBO run: budget, deadline, simulation count and property records."""

    records: list[PropertyRecord]
    simulate: Callable[[list[float]], Any]  # admissible meals -> simulator result (one simulation)
    max_simulations: int
    initial_samples: int
    deadline: Deadline
    start: float
    to_meals: Callable[[Sequence[float]], list[float]] = meals_from_unit
    admissible: Callable[[Sequence[float]], bool] = is_admissible
    observer: Observer | None = None
    log: Callable[[str], None] = lambda _: None
    simulations: int = 0
    #: The last simulation, until it is monitored (it stays set if the run stops before that).
    unmonitored: Simulation | None = field(default=None, init=False)

    def elapsed(self) -> float:
        return self.deadline.clock() - self.start

    def all_falsified(self) -> bool:
        return all(r.falsified for r in self.records)

    def before_simulation(self) -> None:
        if self.all_falsified():
            raise CampaignStop(ALL_FALSIFIED)
        if self.simulations >= self.max_simulations:
            raise CampaignStop(BUDGET_EXHAUSTED)
        self.deadline.check()

    def run_simulation(self, x: Sequence[float]) -> Simulation:
        self.before_simulation()
        meals = self.to_meals(x)
        if not self.admissible(meals):  # cannot happen with meals_from_unit; never simulated
            raise AssertionError(f"inadmissible meal sequence {meals}")
        value = self.simulate(meals)
        self.simulations += 1
        sim = Simulation(self.simulations, "initial" if self.simulations <= self.initial_samples else "bo", meals, value)
        self.unmonitored = sim
        # A simulation finishing after the deadline is counted but is never monitored.
        self.deadline.check()
        return sim

    def record_unmonitored(self) -> None:
        """Report a counted simulation that was never monitored (it ended after the deadline, or
        monitoring failed) to the observer with no robustness values, so it is not lost."""
        sim, self.unmonitored = self.unmonitored, None
        if sim is not None and self.observer is not None:
            self.observer(sim, {}, [])

    def monitored(self, sim: Simulation, robustness: dict[str, float]) -> None:
        """Record the robustness values that ConBO's ``Requirement.evaluate`` computed on ``sim``."""
        self.unmonitored = None
        new: list[PropertyRecord] = []
        for record in self.records:
            if record.name not in robustness:
                continue
            value = robustness[record.name]
            record.best = min(record.best, value)
            if value < 0.0 and not record.falsified:
                record.falsified_at_sim = sim.number
                record.falsified_at_time = self.elapsed()
                record.falsifying_robustness = value
                record.meals = list(sim.meals)
                new.append(record)
                self.log(f"{record.name} falsified at simulation {sim.number} ({record.falsified_at_time:.2f} s)")
        if self.observer is not None:
            self.observer(sim, robustness, new)


# --- psy-taliro 1.0.0b9 model and ConBO requirement ------------------------------------------------


class SutModel(Model[Simulation, Simulation]):
    """psy-taliro model: one SUT simulation per ConBO evaluation; never returns a failure result."""

    def __init__(self, campaign: Campaign):
        self.campaign = campaign

    def simulate(self, inputs, interval):
        sim = self.campaign.run_simulation(list(inputs.static))
        # psy-taliro passes trace.states to the specification; the single state is the simulation.
        return ExtraResult(StaliroTrace([0.0], [sim]), sim)


class PropertyComponent:
    """Drop-in for ConBO's ``Component`` whose robustness is the benchmark's own property.

    Same attributes and bookkeeping as ``lsemibo.coreAlgorithm.specification.Component``; only the
    monitor differs (``PropertyRecord.robustness`` instead of a psy-taliro ``RTAMTDense``).
    """

    def __init__(self, identifier: int, record: PropertyRecord, tf_dim: int):
        self.id = identifier
        self.record = record
        self.spec = record.formula
        self.count = 0
        self.robustness_history: list[list[float]] = []
        self.falsified = False
        self.io_mapping = np.ones(tf_dim, dtype=int)  # every property depends on every input
        self.monitoring_time: list[float] = []

    def __call__(self, states, times):
        self.count += 1
        start = time.perf_counter()
        robustness = float(self.record.robustness(states[0].value))
        self.monitoring_time.append(time.perf_counter() - start)
        self.robustness_history.append([self.count, robustness])
        if robustness < 0:
            self.falsified = True
        return robustness


class PropertyRequirement(Requirement):
    """ConBO ``Requirement`` over the selected properties; ``evaluate`` is ConBO's own."""

    def __init__(self, campaign: Campaign, tf_dim: int):
        self.campaign = campaign
        self.tf_dim = tf_dim
        self.component_list = [r.formula for r in campaign.records]
        self.predicate_mapping: dict = {}
        self._build()

    def _build(self) -> None:
        self.requirements = [PropertyComponent(i, r, self.tf_dim) for i, r in enumerate(self.campaign.records)]
        self.overall_count = 0

    @property
    def specification_reset(self):  # LSemiBOOptimizer accesses this property before optimizing
        self._build()

    @property
    def failure_cost(self) -> float:  # psy-taliro protocol; SutModel never reports failures
        return math.inf

    def evaluate(self, states, times):
        result = super().evaluate(states, times)  # {component id: robustness} of unfalsified ones
        self.campaign.monitored(states[0], {self.campaign.records[i].name: v for i, v in result.items()})
        return result


# --- Running a campaign ----------------------------------------------------------------------------


@dataclass
class Outcome:
    status: str
    simulations: int
    elapsed: float
    error: str | None = None
    records: list[PropertyRecord] = field(default_factory=list)


def run_conbo(
    campaign: Campaign,
    config: ConBOConfig,
    gpr_model: Any,
    *,
    seed: int,
    tf_dim: int = REFERENCE_CONSTRAINTS.horizon_steps,
    conbo_log=None,
) -> Outcome:
    """Run native ConBO-LS on ``campaign`` until all properties are falsified, the budget is used,
    the deadline passes, or an error occurs. Errors are reported as status ``ERROR``.

    ``conbo_log`` (a text file) receives ConBO's own console output and progress bar.
    """
    config.validate()
    validate_seed(seed)
    # ConBO draws from numpy's global generator (uniform sampling, property sampling, minGP_pred),
    # besides the two seeds below; torch's generator is used by GP hyperparameter fitting.
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
    except ImportError:  # pragma: no cover
        pass
    status, error = None, None
    redirect = contextlib.nullcontext() if conbo_log is None else _redirected(conbo_log)
    try:
        optimizer = LSemiBOOptimizer(
            method=config.method,
            is_budget=config.is_budget,
            max_budget=config.max_budget,
            cs_budget=config.cs_budget,
            top_k=config.top_k,
            classified_sample_bias=config.classified_sample_bias,
            tf_dim=tf_dim,
            R=config.R,
            M=config.M,
            gpr_model=gpr_model,
            classifier_model=InternalClassifier(),
            is_type=config.is_type,
            cs_type=config.cs_type,
            pi_type=config.pi_type,
            seed=seed,
        )
        options = Options(
            runs=1,
            iterations=config.max_budget,
            seed=seed,
            static_parameters=[(0.0, 1.0)] * tf_dim,
            interval=(0, 1),  # unused by SutModel
        )
        with redirect:
            try:
                staliro(SutModel(campaign), PropertyRequirement(campaign, tf_dim), optimizer, options)
            finally:
                campaign.record_unmonitored()
    except CampaignStop as stop:
        status = stop.status
    except Exception:  # noqa: BLE001 - report any backend failure with its traceback
        status, error = ERROR, traceback.format_exc()
    if status is None:  # ConBO returned on its own
        status = ALL_FALSIFIED if campaign.all_falsified() else BUDGET_EXHAUSTED
    return Outcome(status, campaign.simulations, campaign.elapsed(), error, campaign.records)


@contextlib.contextmanager
def _redirected(stream):
    with contextlib.redirect_stdout(stream), contextlib.redirect_stderr(stream):
        try:
            yield
        finally:
            stream.flush()


def console() -> Callable[[str], None]:
    """A logger that writes to the real stdout even while ConBO's output is redirected."""
    out = sys.stdout
    return lambda message: print(message, file=out, flush=True)
