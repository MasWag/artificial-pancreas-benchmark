"""falsify.py on the benchmark with small budgets: parametrization, CLI, result files and replay."""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("lsemibo")

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from adapter import ALL_FALSIFIED, BUDGET_EXHAUSTED, ERROR, ConBOConfig, meals_from_unit  # noqa: E402
from falsify import benchmark_simulator, main, run_campaign, select_properties  # noqa: E402

from apbench import Benchmark, BenchmarkConfig  # noqa: E402
from apbench.admissibility import is_admissible, remaining_allowance  # noqa: E402
from apbench.properties import default_properties, evaluate, hyperglycemia  # noqa: E402

DEFAULT_NAMES = [p.name for p in default_properties(720)]
EASY = hyperglycemia(160.0)  # glucose starts near 149 mg/dL: falsified by most meal sequences
QUIET = lambda _: None  # noqa: E731
FAST = ["--cs-budget", "50", "--R", "2", "--M", "50", "--quiet"]


def read_runs(d):
    with open(d / "runs.csv") as f:
        return list(csv.DictReader(f))


# --- Input parametrization ------------------------------------------------------------------------


def test_parametrization_is_deterministic_admissible_and_continuous():
    rng = np.random.default_rng(0)
    for _ in range(10_000):
        x = rng.random(24)
        meals = meals_from_unit(x)
        assert meals == meals_from_unit(x.tolist())
        assert is_admissible(meals)
        for k, m in enumerate(meals):
            assert m == min(1.0, max(0.0, x[k])) * remaining_allowance(meals[:k])


def test_parametrization_boundaries():
    full = meals_from_unit([1.0] * 24)  # always exhausts the allowance
    assert full[:5] == [80.0, 40.0, 0.0, 0.0, 80.0] and sum(full) == 300.0 and is_admissible(full)
    assert meals_from_unit([0.0] * 24) == [0.0] * 24
    assert meals_from_unit([-1.0, 2.0] + [0.5] * 22)[:2] == [0.0, 80.0]  # clipped
    window = meals_from_unit([0.75, 1.0, 1.0, 1.0] + [0.0] * 20)
    assert window[:4] == [60.0, 60.0, 0.0, 0.0]  # rolling two-hour limit, exactly 120 g
    total = meals_from_unit([1.0 / 3.0] * 24)
    assert sum(total) <= 300.0 and is_admissible(total)
    for bad in ([0.5] * 23, [float("nan")] + [0.5] * 23):
        with pytest.raises(ValueError):
            meals_from_unit(bad)


def test_property_selection():
    assert [p.name for p in select_properties(None)] == DEFAULT_NAMES
    assert [p.name for p in select_properties(["hypo_70", "hyper_300"])] == ["hypo_70", "hyper_300"]
    for bad in (["nope"], ["hyper_300", "hyper_300"], []):
        with pytest.raises(ValueError):
            select_properties(bad)


# --- Campaigns ------------------------------------------------------------------------------------


def replay(cx_file: Path, controller: str):
    """Replay a counterexample with a fresh benchmark and the reference property evaluator."""
    cx = json.loads(cx_file.read_text())
    assert cx["controller"] == controller
    assert is_admissible(cx["meals"])
    trace = Benchmark(BenchmarkConfig(controller=controller)).simulate(cx["meals"])
    return cx, evaluate(default_properties(720) + [EASY], trace)[cx["property"]]


@pytest.mark.parametrize("controller", ["ppo", "rppo"])
def test_short_campaign_all_properties_and_replay(tmp_path, controller):
    summary = main(
        ["--controller", controller, "--seed", "1", "--max-budget", "11", "--initial-budget", "10",
         "--output-dir", str(tmp_path), *FAST]
    )  # fmt: skip
    assert summary["status"] in (BUDGET_EXHAUSTED, ALL_FALSIFIED)
    assert summary["selected_properties"] == DEFAULT_NAMES
    assert summary["config"]["controller"] == controller
    assert summary["conbo"]["max_budget"] == 11 and summary["conbo"]["is_budget"] == 10
    rows = read_runs(tmp_path)
    assert len(rows) == summary["total_simulations"] <= 11
    assert summary["total_simulated_minutes"] == 720.0 * len(rows)
    assert [r["phase"] for r in rows[:10]] == ["initial"] * 10
    on_disk = json.loads((tmp_path / "summary.json").read_text())
    assert on_disk["status"] == summary["status"] and on_disk["properties"] == summary["properties"]
    for r in summary["properties"]:
        if not r["falsified"]:
            assert r["counterexample"] is None and r["best_robustness"] >= 0
            continue
        cx, robustness = replay(tmp_path / r["counterexample"], controller)
        assert robustness < 0 and robustness == r["falsifying_robustness"] == cx["robustness"]
        assert cx["meals"] == r["meals"] and cx["simulation"] == r["first_falsification_simulation"]
        row = rows[cx["simulation"] - 1]
        assert [float(m) for m in row["meals"].split()] == cx["meals"]
        assert float(row[r["name"]]) == robustness
        assert all(row2[r["name"]] == "" for row2 in rows[cx["simulation"] :])  # eliminated
        assert (tmp_path / "counterexamples" / f"{r['name']}_minutes.csv").exists()


def test_single_property_campaign_stops_when_falsified(tmp_path):
    result = run_campaign(
        [EASY], tmp_path, controller="nominal-basal", seed=2, log=QUIET,
        conbo=ConBOConfig(is_budget=5, max_budget=8, cs_budget=50, R=2, M=50),
    )  # fmt: skip
    rec = result.summary["properties"][0]
    assert result.summary["status"] == ALL_FALSIFIED and rec["falsified"]
    assert result.summary["total_simulations"] == rec["first_falsification_simulation"]
    _, robustness = replay(tmp_path / rec["counterexample"], "nominal-basal")
    assert robustness == rec["falsifying_robustness"] < 0


def test_seed_reproducibility(tmp_path):
    for d in ("a", "b"):
        run_campaign(
            select_properties(["hypo_70", "hyper_300"]), tmp_path / d, controller="nominal-basal", seed=5,
            log=QUIET, conbo=ConBOConfig(is_budget=4, max_budget=4),
        )  # fmt: skip
    assert read_runs(tmp_path / "a") == read_runs(tmp_path / "b")


def test_simulation_failure_keeps_earlier_counterexamples(tmp_path):
    config, simulate = benchmark_simulator("nominal-basal")
    calls = []

    def failing(meals):
        calls.append(meals)
        if len(calls) == 3:
            raise RuntimeError("simulator crashed")
        return simulate(meals)

    result = run_campaign(
        [EASY, default_properties(720)[0]], tmp_path, seed=1, log=QUIET, simulator=(config, failing),
        conbo=ConBOConfig(is_budget=5, max_budget=8),
    )  # fmt: skip
    on_disk = json.loads((tmp_path / "summary.json").read_text())
    assert result.outcome.status == on_disk["status"] == ERROR
    assert "simulator crashed" in on_disk["error"]
    assert on_disk["total_simulations"] == 2
    easy = on_disk["properties"][0]
    assert easy["falsified"] and easy["first_falsification_simulation"] <= 2
    assert (tmp_path / easy["counterexample"]).exists()


def test_cli_rejects_bad_arguments(tmp_path):
    for bad in (["--properties", "nope"], ["--initial-budget", "20", "--max-budget", "10"], ["--timeout", "0"]):
        with pytest.raises(SystemExit):
            main([*bad, "--output-dir", str(tmp_path)])
