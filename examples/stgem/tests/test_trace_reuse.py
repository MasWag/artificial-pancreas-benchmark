"""Tests of the trace-reuse orchestration (trace_reuse.py) with small synthetic models (no simulator)."""

from __future__ import annotations

import math
import sys
from pathlib import Path

import pytest

pytest.importorskip("stgem")

from stgem.features import FeatureVector, Real  # noqa: E402
from stgem.limit import CriticalTestCount, ExecutionCount  # noqa: E402
from stgem.sut import SystemUnderTest  # noqa: E402
from stgem.testgenerator.random import RandomGenerator  # noqa: E402
from stgem.testsuitegenerator import ExploreExploitOneGoal  # noqa: E402
from stgem.testsuitegenerator import run as stgem_run  # noqa: E402
from stgem.testsuitegenerator.ogan import OGAN_TestSuiteGenerator, get_parameters  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from trace_reuse import (  # noqa: E402
    ALL_FALSIFIED,
    BUDGET_EXHAUSTED,
    GOAL,
    MIN_POSITIVE,
    TIMEOUT,
    GoalFeature,
    normalize,
    run_multi_property,
)


def _ifv() -> FeatureVector:
    return FeatureVector(features=[Real("u0", 0.0, 100.0), Real("u1", 0.0, 100.0)])


class ScriptedModel:
    """Returns the scripted peaks in order (then the last one forever), ignoring the inputs."""

    def __init__(self, peaks: list[float], clock: "FakeClock | None" = None):
        self.peaks = peaks
        self.calls = 0
        self.clock = clock

    def new_ifv(self):
        return _ifv()

    def simulate(self, input_fv):
        peak = self.peaks[min(self.calls, len(self.peaks) - 1)]
        self.calls += 1
        if self.clock is not None:
            self.clock.now += 1.0
        return peak


class InputModel:
    """The trace is the maximum of the inputs; records the inputs it is called with."""

    def __init__(self):
        self.samples: list[list[float]] = []

    def new_ifv(self):
        return _ifv()

    def simulate(self, input_fv):
        u = [float(v) for v in input_fv.to_list()]
        self.samples.append(u)
        return max(u)


class FakeClock:
    def __init__(self):
        self.now = 0.0

    def __call__(self) -> float:
        return self.now


def below(bound: float):
    """Specification "always (x < bound)" on a trace summarized by its peak: robustness bound - peak."""
    return lambda peak: bound - peak


def random_generator():
    """Uniform random search as a stgem test suite generator (fast; no training)."""
    return ExploreExploitOneGoal(
        explore_generator=RandomGenerator(), exploit_generator=None, resources_for_exploration=1.0
    )


def ogan_generator(iterations: int):
    return lambda: OGAN_TestSuiteGenerator(parameters=get_parameters("default", iterations, network_type="dense"))


def _run(model, bounds, iterations, make_generator=random_generator, **kwargs):
    specs = [(f"phi{i}", f"always (x < {b:g})", below(b)) for i, b in enumerate(bounds, start=1)]
    return run_multi_property(
        model, specs, make_generator, iterations=iterations, seed=1, log=lambda _: None, **kwargs
    )


# --- Normalization ----------------------------------------------------------------------------


def test_normalize_is_zero_iff_negative_and_monotone():
    assert normalize(-1e-300, 100.0) == normalize(-5.0, 100.0) == 0.0
    assert normalize(0.0, 100.0) == MIN_POSITIVE > 0.0
    assert normalize(25.0, 100.0) == 0.25 and normalize(100.0, 100.0) == 1.0
    assert normalize(1e7, 100.0) == normalize(math.inf, 100.0) == 1.0
    values = [-1.0, 0.0, 1e-20, 1.0, 50.0, 99.0, 1e6]
    assert [normalize(v, 100.0) for v in values] == sorted(normalize(v, 100.0) for v in values)
    with pytest.raises(ValueError):
        normalize(math.nan, 100.0)


def test_goal_reads_goal_output_feature():
    fv = FeatureVector(features=[Real("phi1"), Real(GOAL, 0.0, 1.0)])
    fv.set([30.0, 0.25])
    assert GoalFeature()(fv) == 0.25


def test_generator_learns_the_normalized_robustness():
    seen = []

    class Recorder(ExploreExploitOneGoal):
        def step(self):
            r = super().step()
            seen.append(r["robustness"])
            return r

    model = ScriptedModel([10.0, 40.0, 97.0])
    gen = lambda: Recorder(explore_generator=RandomGenerator(), exploit_generator=None, resources_for_exploration=1.0)  # noqa: E731
    summary = _run(model, [95], 10, make_generator=gen, scale=1000.0)
    # robustness 95 - peak divided by the scale; negative robustness is the critical goal value 0
    assert seen == [0.085, 0.055, 0.0] and summary.records[0].falsified_at_sim == 3


def test_rejects_reserved_or_duplicate_names():
    with pytest.raises(ValueError):
        run_multi_property(ScriptedModel([1.0]), [(GOAL, "f", below(1))], random_generator, iterations=3, seed=1)
    with pytest.raises(ValueError):
        run_multi_property(
            ScriptedModel([1.0]), [("a", "f", below(1)), ("a", "g", below(2))], random_generator, iterations=3, seed=1
        )


# --- Orchestration ----------------------------------------------------------------------------


def test_one_trace_falsifies_multiple_specifications():
    model = ScriptedModel([80.0, 97.0, 10.0])
    summary = _run(model, [90, 95, 1000], 20)
    phi1, phi2, phi3 = summary.records

    assert phi1.falsified_at_sim == phi2.falsified_at_sim == 2
    assert (phi1.via, phi2.via) == ("target", "reuse")
    assert phi1.target_status == "falsified" and phi1.target_sims == 2
    assert phi2.target_status == "skipped" and phi2.target_sims == 0
    assert phi3.target_status == "budget" and phi3.target_sims == 20
    # The trace falsifying two specifications is counted once
    assert summary.simulations == model.calls == 22
    assert summary.num_falsified == 2
    assert summary.status == BUDGET_EXHAUSTED


def test_incidentally_falsified_specification_is_skipped():
    model = ScriptedModel([10.0, 10.0, 97.0, 10.0])
    summary = _run(model, [1000, 95], 10)
    phi1, phi2 = summary.records

    assert phi1.target_status == "budget" and phi1.target_sims == 10
    assert phi2.falsified_at_sim == 3 and phi2.via == "reuse"
    assert phi2.target_status == "skipped" and phi2.target_sims == 0
    assert summary.simulations == model.calls == 10


def test_non_violating_traces_change_nothing():
    model = ScriptedModel([10.0])
    summary = _run(model, [90, 95], 5)

    assert summary.num_falsified == 0
    assert all(not r.falsified and r.via is None for r in summary.records)
    assert [r.target_status for r in summary.records] == ["budget", "budget"]
    assert summary.status == BUDGET_EXHAUSTED
    assert summary.simulations == model.calls == 10


def test_all_falsified_status_and_no_extra_simulation():
    model = ScriptedModel([10.0, 97.0])
    summary = _run(model, [90, 95], 50)

    assert summary.status == ALL_FALSIFIED
    # stgem's CriticalTestCount(1) stops the search at once: no simulation follows the falsifying one
    assert summary.simulations == model.calls == 2


def test_simulations_equal_targeted_executions():
    model = InputModel()
    summary = _run(model, [99, 99.5, 1000], 30)

    assert summary.simulations == len(model.samples) == sum(r.target_sims for r in summary.records)


def test_zero_robustness_is_not_a_falsification():
    model = ScriptedModel([50.0])
    summary = _run(model, [50], 15)
    record = summary.records[0]

    assert record.best_cost == 0.0
    assert not record.falsified
    assert record.target_sims == 15 and record.target_status == "budget"


def test_timeout_stops_search_and_drops_late_falsification():
    clock = FakeClock()
    # Simulations finish at t = 1, 2, ...; the sixth one would falsify phi2 but ends after 5.5 s
    model = ScriptedModel([10.0] * 5 + [97.0], clock=clock)
    summary = _run(model, [1000, 95], 100, timeout=5.5, clock=clock)
    phi1, phi2 = summary.records

    assert summary.status == TIMEOUT
    assert summary.simulations == model.calls == 6
    assert not phi2.falsified
    assert phi1.target_status == "timeout" and phi2.target_status == "timeout"


def test_observer_sees_each_monitored_simulation_once():
    model = ScriptedModel([80.0, 97.0, 10.0])
    calls = []
    summary = _run(
        model,
        [90, 95, 1000],
        4,
        observer=lambda sim, target, _, costs, new: calls.append((sim, target, sorted(costs), [r.name for r in new])),
    )
    assert [c[0] for c in calls] == list(range(1, summary.simulations + 1))
    assert calls[0] == (1, "phi1", ["phi1", "phi2", "phi3"], [])
    assert calls[1] == (2, "phi1", ["phi1", "phi2", "phi3"], ["phi1", "phi2"])
    assert all(c[1] == "phi3" and c[2] == ["phi3"] and c[3] == [] for c in calls[2:])


def test_observer_not_called_for_late_simulation_after_timeout():
    clock = FakeClock()
    model = ScriptedModel([10.0] * 5 + [97.0], clock=clock)
    calls = []
    summary = _run(model, [1000, 95], 100, timeout=5.5, clock=clock, observer=lambda sim, *_: calls.append(sim))
    assert summary.simulations == 6 and calls == [1, 2, 3, 4, 5]


@pytest.mark.parametrize("bad", [{"iterations": 0}, {"iterations": 3, "scale": 0.0}])
def test_rejects_invalid_budget_and_scale(bad):
    kwargs = {"iterations": 3, "seed": 1, **bad}
    with pytest.raises(ValueError):
        run_multi_property(ScriptedModel([1.0]), [("phi", "f", below(1))], random_generator, **kwargs)


# --- Equivalence with a native stgem run --------------------------------------------------------


class NativeSUT(SystemUnderTest):
    """A plain stgem SUT: outputs the robustness of one specification."""

    def __init__(self, model, spec):
        super().__init__()
        self.model, self.spec = model, spec

    def new_ifv(self):
        return self.model.new_ifv()

    def execute_test_fv(self, input_fv):
        ofv = FeatureVector(features=[Real(GOAL, 0.0, 1.0)])
        ofv.set([normalize(self.spec(self.model.simulate(input_fv)), 100.0)])
        return ofv, {}


@pytest.mark.parametrize("bound", [90.0, 1000.0])  # falsifiable (an input above 90) or not
def test_single_property_matches_native_stgem_ogan(bound):
    iterations = 12
    native_model = InputModel()
    tsg = ogan_generator(iterations)()
    tsg.setup(
        sut=NativeSUT(native_model, below(bound)),
        goal=GoalFeature(),
        limit=ExecutionCount(iterations) & CriticalTestCount(1),
        seed=1,
    )
    data = stgem_run(tsg)
    native_costs = [bound - max(u) for u in native_model.samples]

    model = InputModel()
    summary = _run(model, [bound], iterations, make_generator=ogan_generator(iterations), scale=100.0)
    record = summary.records[0]

    assert model.samples == native_model.samples and len(data) == len(native_costs)
    assert summary.simulations == len(native_costs)
    assert record.falsified == (min(native_costs) < 0.0)
    assert record.best_cost == min(native_costs)
    assert record.falsified == (bound < 100.0)  # OGAN finds an input above 90 within the budget
