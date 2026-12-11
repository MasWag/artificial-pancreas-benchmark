"""Multi-property falsification with stgem that reuses SUT traces across specifications.

The specifications are targeted one at a time, in the given order, each by a fresh stgem test
suite generator (OGAN by default) whose goal is the robustness of the targeted specification only.
Every trace simulated during a search is also monitored against all the specifications that are
not falsified yet, and such incidental falsifications are recorded immediately. A specification
falsified this way is never targeted. No generator state is shared between searches.

A trace falsifies a specification iff its robustness (``specification(trace)``, the verdict) is
strictly negative. stgem's generators learn from a goal value in [0, 1] and count a test as
critical when it is <= 0. The goal value of the target is its robustness divided by a fixed
scale (:func:`normalize`): 0 iff the robustness is negative, otherwise in (0, 1]. Hence a
targeted search stops (``CriticalTestCount(1)``) exactly at the first falsification of its
target, and zero robustness is inconclusive.

The specifications are plain functions of the trace; this module itself only uses
stgem's search components (features, limits, SUT and monitor interfaces, test suite generators).

An optional observer is notified of every monitored simulation (for logging and for saving
counterexamples without re-simulating).
"""

from __future__ import annotations

import math
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any, Protocol

from stgem.features import FeatureVector, Real
from stgem.limit import CriticalTestCount, ExecutionCount
from stgem.monitor import Monitor
from stgem.sut import SystemUnderTest
from stgem.testsuitegenerator import TestSuiteGenerator, run

ALL_FALSIFIED = "ALL_FALSIFIED"
BUDGET_EXHAUSTED = "BUDGET_EXHAUSTED"
TIMEOUT = "TIMEOUT"

#: Normalized goal value of a non-negative robustness that would otherwise round to 0. It keeps
#: zero robustness (inconclusive) apart from falsification, which is the only goal value 0.
MIN_POSITIVE = 1e-12


def normalize(robustness: float, scale: float) -> float:
    """stgem's goal value in [0, 1]: 0 iff ``robustness < 0``, else ``robustness / scale``.

    Non-negative values are clipped to [``MIN_POSITIVE``, 1]. The map is monotone, linear on
    [0, ``scale``] and saturates at 1 above it.
    """
    r = float(robustness)
    if math.isnan(r):
        raise ValueError("robustness is NaN")
    if r < 0.0:
        return 0.0
    return min(1.0, max(r / scale, MIN_POSITIVE))


class Model(Protocol):
    """What the campaign needs from a system: its stgem input features and one simulation."""

    def new_ifv(self) -> FeatureVector: ...

    def simulate(self, input_fv: FeatureVector) -> Any: ...


@dataclass
class SpecRecord:
    name: str
    formula: str
    specification: Callable[[Any], float]  # trace -> robustness (raw, unnormalized): the verdict
    best_cost: float = float("inf")
    falsified_at_sim: int | None = None
    falsified_at_time: float | None = None
    falsifying_cost: float | None = None
    via: str | None = None  # "target" or "reuse"
    target_sims: int = 0
    target_elapsed: float = 0.0
    target_status: str = "not_reached"  # "falsified", "budget", "timeout", "skipped", "not_reached"

    @property
    def falsified(self) -> bool:
        return self.falsified_at_sim is not None


@dataclass
class Summary:
    records: list[SpecRecord]
    simulations: int
    elapsed: float
    status: str

    @property
    def num_falsified(self) -> int:
        return sum(1 for record in self.records if record.falsified)


class _Timeout(Exception):
    pass


#: ``observer(simulation, target, trace, costs, newly_falsified)``: called once per monitored
#: simulation with its 1-based number, the name of the targeted specification, the simulated trace
#: (the model's ``simulate`` result), the raw robustness of every monitored specification, and the
#: records falsified for the first time by this trace.
Observer = Callable[[int, str, Any, dict[str, float], list[SpecRecord]], None]


@dataclass
class _Campaign:
    model: Model
    records: list[SpecRecord]
    clock: Callable[[], float]
    start: float
    deadline: float | None
    log: Callable[[str], None]
    observer: Observer | None = None
    simulations: int = 0

    def elapsed(self) -> float:
        return self.clock() - self.start

    def timed_out(self) -> bool:
        return self.deadline is not None and self.clock() >= self.deadline


#: Name of the SUT output feature holding the target's goal value.
GOAL = "goal"


class GoalFeature(Monitor):
    """stgem goal: the value of the SUT output feature :data:`GOAL` (already in [0, 1])."""

    def __call__(self, obj: FeatureVector | dict, *args, **kwargs) -> float:
        return float(obj[GOAL])

    def __str__(self) -> str:
        return f"output feature {GOAL!r}"


class _ReusingSUT(SystemUnderTest):
    """SUT for one targeted search: simulate once, monitor all pending specifications.

    Its output features are the raw robustness values of all specifications (NaN for those that
    were not monitored because they are already falsified; the target's is always present) and
    :data:`GOAL`, the target's goal value.
    """

    def __init__(self, campaign: _Campaign, target: SpecRecord, scale: float):
        super().__init__()
        self.campaign = campaign
        self.target = target
        self.scale = scale
        self.simulations = 0

    def new_ifv(self) -> FeatureVector:
        return self.campaign.model.new_ifv()

    def new_ofv(self) -> FeatureVector:
        robustness = [Real(record.name) for record in self.campaign.records]
        return FeatureVector(features=[*robustness, Real(GOAL, 0.0, 1.0)])

    def execute_test_fv(self, input_fv: FeatureVector):
        campaign = self.campaign
        if campaign.timed_out():
            raise _Timeout()

        start = time.perf_counter()
        trace = campaign.model.simulate(input_fv)
        execution_time = time.perf_counter() - start
        campaign.simulations += 1
        self.simulations += 1

        # A simulation finishing after the deadline is counted but cannot falsify anything.
        if campaign.timed_out():
            raise _Timeout()

        costs: dict[str, float] = {}
        newly_falsified: list[SpecRecord] = []
        for record in campaign.records:
            if record.falsified and record is not self.target:
                continue
            cost = float(record.specification(trace))
            costs[record.name] = cost
            record.best_cost = min(record.best_cost, cost)
            if cost < 0.0 and not record.falsified:
                record.falsified_at_sim = campaign.simulations
                record.falsified_at_time = campaign.elapsed()
                record.falsifying_cost = cost
                record.via = "target" if record is self.target else "reuse"
                newly_falsified.append(record)
                campaign.log(
                    f"{record.name} falsified at simulation {record.falsified_at_sim} "
                    f"({record.falsified_at_time:.2f} s, via {record.via})"
                )

        if campaign.observer is not None:
            campaign.observer(campaign.simulations, self.target.name, trace, costs, newly_falsified)

        goal = normalize(costs[self.target.name], self.scale)
        output_fv = self.new_ofv()
        output_fv.set([costs.get(record.name, math.nan) for record in campaign.records] + [goal])
        return output_fv, {"execution_time": execution_time}


def run_multi_property(
    model: Model,
    specifications: Sequence[tuple[str, str, Callable[[Any], float]]],
    make_generator: Callable[[], TestSuiteGenerator],
    *,
    iterations: int,
    seed: int,
    scale: float = 100.0,
    timeout: float | None = None,
    clock: Callable[[], float] = time.perf_counter,
    log: Callable[[str], None] = print,
    observer: Observer | None = None,
) -> Summary:
    """Falsify the given (name, formula, specification) tuples, reusing every simulated trace.

    ``specification(trace)`` is the robustness that decides falsification; the generators learn
    from :func:`normalize` of it with ``scale``. Each targeted search runs a new test suite generator from
    ``make_generator()``, seeded with ``seed``, with the target's goal value and the stgem limit
    ``ExecutionCount(iterations) & CriticalTestCount(1)``. The optional ``timeout`` (in seconds)
    bounds the whole campaign; it is checked before and after each simulation. The optional
    ``observer`` is called after each simulation whose trace is monitored (see :data:`Observer`).
    """
    if iterations <= 0:
        raise ValueError("iterations must be positive")
    if not scale > 0:
        raise ValueError("scale must be positive")

    records = [SpecRecord(*spec) for spec in specifications]
    names = [record.name for record in records]
    if len(set(names)) != len(names) or GOAL in names:
        raise ValueError(f"specification names must be distinct and not {GOAL!r}; got {names}")
    start = clock()
    campaign = _Campaign(
        model=model,
        records=records,
        clock=clock,
        start=start,
        deadline=None if timeout is None else start + timeout,
        log=log,
        observer=observer,
    )
    status = BUDGET_EXHAUSTED

    for index, record in enumerate(records):
        if record.falsified:
            record.target_status = "skipped"
            continue
        if campaign.timed_out():
            status = TIMEOUT
            for pending in records[index:]:
                if not pending.falsified:
                    pending.target_status = "timeout"
            break

        log(f"Start falsifying {record.name}")
        sut = _ReusingSUT(campaign, record, scale)
        tsg = make_generator()
        tsg.setup(
            sut=sut,
            goal=GoalFeature(),
            limit=ExecutionCount(iterations) & CriticalTestCount(1),
            seed=seed,
        )
        search_start = clock()
        try:
            run(tsg, quiet=True)
        except _Timeout:
            status = TIMEOUT
            for pending in records[index:]:
                if not pending.falsified:
                    pending.target_status = "timeout"
            break
        finally:
            record.target_sims = sut.simulations
            record.target_elapsed = clock() - search_start

        record.target_status = "falsified" if record.via == "target" else "budget"

    if all(record.falsified for record in records):
        status = ALL_FALSIFIED

    return Summary(records, campaign.simulations, campaign.elapsed(), status)


__all__ = [
    "ALL_FALSIFIED",
    "BUDGET_EXHAUSTED",
    "GOAL",
    "GoalFeature",
    "MIN_POSITIVE",
    "Model",
    "Observer",
    "SpecRecord",
    "Summary",
    "TIMEOUT",
    "normalize",
    "run_multi_property",
]
