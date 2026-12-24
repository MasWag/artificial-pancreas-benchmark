"""Native ConBO-LS runs on small synthetic problems: accounting, elimination, stopping and errors.

No benchmark simulation is involved. A "simulation" maps the optimization variables (used directly
as inputs) to a record of them; properties are cheap functions of that record.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path

import pytest

pytest.importorskip("lsemibo")

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from adapter import (
    ALL_FALSIFIED,
    BUDGET_EXHAUSTED,
    ERROR,
    TIMEOUT,
    Campaign,
    CampaignStop,
    ConBOConfig,
    Deadline,
    PropertyRecord,
    run_conbo,
)
from gpr import DeadlineGPR, make_gpr

DIM = 3
SMALL = ConBOConfig(is_budget=5, max_budget=8, cs_budget=20, top_k=2, R=2, M=20)


@dataclass
class Run:
    x: tuple[float, ...]


class Clock:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t


class Toy:
    """Synthetic campaign: counts simulations and remembers which object each property saw."""

    def __init__(self, props, *, simulate=None, admissible=lambda m: True, timeout=None, clock=None, max_simulations=None, config=SMALL):
        self.clock = clock or Clock()
        self.calls: list[tuple[float, ...]] = []
        self.seen: dict[str, list[int]] = {name: [] for name, _ in props}
        self.rows: list[tuple[int, str, dict[str, float], int]] = []
        self.config = config

        def monitor(name, fn):
            def robustness(run):
                self.seen[name].append(id(run))
                return fn(run.x)

            return robustness

        def default_simulate(meals):
            self.calls.append(tuple(meals))
            return Run(tuple(meals))

        self.campaign = Campaign(
            records=[PropertyRecord(name, f"toy {name}", monitor(name, fn)) for name, fn in props],
            simulate=simulate or default_simulate,
            max_simulations=max_simulations or config.max_budget,
            initial_samples=config.is_budget,
            deadline=Deadline(None if timeout is None else timeout, self.clock),
            start=0.0,
            to_meals=lambda x: [float(v) for v in x],
            admissible=admissible,
            observer=lambda sim, rob, new: self.rows.append((sim.number, sim.phase, dict(rob), id(sim.value))),
        )

    def run(self, seed=1):
        return run_conbo(self.campaign, self.config, make_gpr("archcomp-cpu", self.campaign.deadline), seed=seed, tf_dim=DIM)


NEVER = ("never", lambda x: 1.0 + sum(x))  # robustness >= 1: never falsified
NEVER2 = ("never2", lambda x: 2.0 - x[0])  # >= 1
EASY = ("easy", lambda x: 0.3 - x[0])  # falsified by most samples
ZERO = ("zero", lambda x: 0.0)  # boundary: satisfied


def test_one_simulation_per_evaluation_and_one_trace_per_row():
    toy = Toy([NEVER, NEVER2])
    out = toy.run()
    assert out.status == BUDGET_EXHAUSTED
    assert out.simulations == len(toy.calls) == SMALL.max_budget
    assert [r[0] for r in toy.rows] == list(range(1, SMALL.max_budget + 1))
    assert [r[1] for r in toy.rows] == ["initial"] * SMALL.is_budget + ["bo"] * (SMALL.max_budget - SMALL.is_budget)
    # every property was monitored exactly once per simulation, on that simulation's object
    for name in ("never", "never2"):
        assert toy.seen[name] == [r[3] for r in toy.rows]
    for (number, _, rob, _), x in zip(toy.rows, toy.calls):
        assert rob == {"never": 1.0 + sum(x), "never2": 2.0 - x[0]}
    assert out.records[0].best == min(1.0 + sum(x) for x in toy.calls)
    assert all(0.0 <= v <= 1.0 for x in toy.calls for v in x)


def test_falsification_elimination_is_native():
    toy = Toy([EASY, NEVER])
    out = toy.run()
    easy = out.records[0]
    assert easy.falsified and easy.falsifying_robustness < 0
    k = easy.falsified_at_sim
    assert toy.calls[k - 1][0] > 0.3 and all(x[0] <= 0.3 for x in toy.calls[: k - 1])
    assert easy.meals == list(toy.calls[k - 1])
    # once falsified, ConBO no longer monitors it (it is also dropped from the GP training data)
    assert all("easy" in rob for n, _, rob, _ in toy.rows if n <= k)
    assert all("easy" not in rob and "never" in rob for n, _, rob, _ in toy.rows if n > k)
    assert len(toy.seen["easy"]) == k
    assert out.status == BUDGET_EXHAUSTED and out.simulations == SMALL.max_budget


def test_stops_when_all_properties_are_falsified():
    toy = Toy([EASY, ("easy2", lambda x: 0.5 - x[1])])
    out = toy.run()
    assert out.status == ALL_FALSIFIED
    last = max(r.falsified_at_sim for r in out.records)
    assert out.simulations == last == len(toy.calls)  # no simulation after the last falsification


def test_zero_robustness_is_not_a_falsification():
    toy = Toy([ZERO, NEVER])
    out = toy.run()
    assert not out.records[0].falsified and out.records[0].best == 0.0
    assert all("zero" in rob for _, _, rob, _ in toy.rows)  # ConBO did not eliminate it either
    assert out.status == BUDGET_EXHAUSTED


def test_external_simulation_budget():
    toy = Toy([NEVER, NEVER2], max_simulations=6)
    out = toy.run()
    assert out.status == BUDGET_EXHAUSTED and out.simulations == len(toy.calls) == 6


def test_timeout_at_simulation_boundary():
    clock = Clock()

    def simulate(meals):
        clock.t += 1.0
        return Run(tuple(meals))

    toy = Toy([NEVER, EASY], simulate=simulate, timeout=2.5, clock=clock)
    out = toy.run()
    assert out.status == TIMEOUT
    # the third simulation ends after the deadline: counted, never monitored, still reported
    assert out.simulations == 3 and [r[0] for r in toy.rows] == [1, 2, 3]
    assert toy.rows[2][2] == {} and toy.rows[1][2] != {}


def test_late_simulation_cannot_falsify():
    clock = Clock()

    def simulate(meals):
        clock.t += 10.0
        return Run((1.0,) * DIM)  # falsifies EASY

    toy = Toy([EASY, NEVER], simulate=simulate, timeout=5.0, clock=clock)
    out = toy.run()
    assert out.status == TIMEOUT and out.simulations == 1
    assert not out.records[0].falsified
    assert [(number, robustness) for number, _, robustness, _ in toy.rows] == [(1, {})]


def test_timeout_inside_surrogate_fit():
    clock = Clock()
    toy = Toy([NEVER, NEVER2], timeout=100.0, clock=clock)
    observer = toy.campaign.observer

    def expire_after_initial_design(sim, rob, new):
        observer(sim, rob, new)
        if sim.number == SMALL.is_budget:
            clock.t = 1000.0  # the next deadline check is in ConBO's first GP fit

    toy.campaign.observer = expire_after_initial_design
    out = toy.run()
    assert out.status == TIMEOUT and out.simulations == SMALL.is_budget


def test_simulation_error_keeps_earlier_falsifications():
    calls = []

    def simulate(meals):
        calls.append(meals)
        if len(calls) == 4:
            raise RuntimeError("simulator failed")
        return Run(tuple(meals) if len(calls) != 2 else (1.0,) * DIM)

    toy = Toy([EASY, NEVER], simulate=simulate)
    out = toy.run()
    assert out.status == ERROR and "simulator failed" in out.error
    assert out.simulations == 3  # the failed simulation is not counted
    assert out.records[0].falsified and out.records[0].falsified_at_sim <= 2


def test_inadmissible_inputs_are_never_simulated():
    toy = Toy([EASY, NEVER], admissible=lambda m: False)
    out = toy.run()
    assert out.status == ERROR and "inadmissible" in out.error
    assert out.simulations == 0 and toy.calls == [] and not any(r.falsified for r in out.records)


def test_monitor_error_is_an_error_not_a_falsification():
    def broken(x):
        raise ValueError("robustness is NaN")

    toy = Toy([("broken", broken), NEVER])
    out = toy.run()
    assert out.status == ERROR and not out.records[0].falsified
    # the simulation whose monitoring failed is counted and reported without robustness values
    assert out.simulations == 1 and [(r[0], r[2]) for r in toy.rows] == [(1, {})]


def test_deadline_checked_after_prediction():
    clock = Clock()

    class SlowPrediction:
        def predict_gpr(self, X):
            clock.t = 10.0
            return "prediction"

    gpr = DeadlineGPR(SlowPrediction(), Deadline(5.0, clock))
    with pytest.raises(CampaignStop) as stop:
        gpr.predict_gpr([[0.0]])
    assert stop.value.status == TIMEOUT


def test_single_property_campaign():
    toy = Toy([NEVER])
    out = toy.run()
    assert out.status == BUDGET_EXHAUSTED and out.simulations == SMALL.max_budget


def test_seed_reproducibility():
    a, b, c = Toy([NEVER, NEVER2]), Toy([NEVER, NEVER2]), Toy([NEVER, NEVER2])
    a.run(seed=3)
    b.run(seed=3)
    c.run(seed=4)
    assert a.calls == b.calls
    assert a.calls != c.calls


def test_config_validation():
    with pytest.raises(ValueError):
        ConBOConfig(method="falsification").validate()
    with pytest.raises(ValueError):
        ConBOConfig(is_budget=10, max_budget=5).validate()
    with pytest.raises(ValueError, match="top_k"):
        ConBOConfig(top_k=1).validate()
    ConBOConfig(top_k=2).validate()


def test_seed_must_be_positive():
    for seed in (0, -1, 2**32):
        toy = Toy([NEVER, NEVER2])
        with pytest.raises(ValueError, match="seed"):
            toy.run(seed=seed)
        assert toy.calls == []
