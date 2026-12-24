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

from adapter import ALL_FALSIFIED, BUDGET_EXHAUSTED, ERROR, TIMEOUT, ConBOConfig, Deadline, meals_from_unit
from falsify import benchmark_simulator, main, run_campaign, select_properties

from apbench import Benchmark, BenchmarkConfig
from apbench.admissibility import is_admissible, remaining_allowance
from apbench.properties import default_properties, evaluate, hyperglycemia

DEFAULT_NAMES = [p.name for p in default_properties(720)]
EASY = hyperglycemia(160.0)  # glucose starts near 149 mg/dL: falsified by most meal sequences
QUIET = lambda _: None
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


BAD_ARGUMENTS = (
    ["--properties", "nope"],
    ["--initial-budget", "20", "--max-budget", "10"],
    ["--timeout", "0"],
    ["--timeout", "nan"],
    ["--timeout", "inf"],
    ["--seed", "0"],
    ["--seed", str(2**32)],
    ["--top-k", "1"],
)


@pytest.mark.parametrize("bad", BAD_ARGUMENTS, ids=lambda a: " ".join(a))
def test_cli_rejects_bad_arguments(tmp_path, bad):
    with pytest.raises(SystemExit) as exit_info:
        main([*bad, "--output-dir", str(tmp_path)])
    assert exit_info.value.code == 2
    assert not (tmp_path / "summary.json").exists()


def test_cli_rejects_archcomp_gpr_without_cuda(tmp_path, monkeypatch):
    import torch

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(SystemExit) as exit_info:
        main(["--gpr", "archcomp", "--output-dir", str(tmp_path)])
    assert exit_info.value.code == 2
    assert not (tmp_path / "summary.json").exists()


def test_run_campaign_rejects_seed_zero_before_writing(tmp_path):
    with pytest.raises(ValueError, match="seed"):
        run_campaign([EASY], tmp_path, seed=0, log=QUIET, simulator=benchmark_simulator("nominal-basal"))
    assert not (tmp_path / "summary.json").exists()


@pytest.mark.parametrize("timeout", [0, -1, float("nan"), float("inf"), float("-inf")])
def test_run_campaign_rejects_invalid_timeout_before_writing(tmp_path, timeout):
    output = tmp_path / "results"
    with pytest.raises(ValueError, match="timeout"):
        run_campaign([EASY], output, timeout=timeout)
    assert not output.exists()


def test_simulator_construction_error_is_reported(tmp_path, monkeypatch):
    import falsify

    def broken(config):
        raise RuntimeError("checkpoint cannot be loaded")

    monkeypatch.setattr(falsify, "Benchmark", broken)
    result = run_campaign([EASY], tmp_path, controller="nominal-basal", seed=1, log=QUIET)
    on_disk = json.loads((tmp_path / "summary.json").read_text())
    assert result.outcome.status == on_disk["status"] == ERROR
    assert "checkpoint cannot be loaded" in on_disk["error"]
    assert on_disk["config"]["controller"] == "nominal-basal"
    assert on_disk["total_simulations"] == 0 and read_runs(tmp_path) == []


def test_simulation_after_deadline_is_in_runs_csv(tmp_path, monkeypatch):
    import falsify

    # Cross the deadline inside the simulation, independent of import and setup time.
    expired = False
    monkeypatch.setattr(falsify, "Deadline", lambda at: Deadline(at, lambda: at if expired else at - 1))
    config, simulate = benchmark_simulator("nominal-basal")

    def slow(meals):
        nonlocal expired
        expired = True
        return simulate(meals)

    result = run_campaign([EASY], tmp_path, seed=1, log=QUIET, timeout=1, simulator=(config, slow))
    on_disk = json.loads((tmp_path / "summary.json").read_text())
    rows = read_runs(tmp_path)
    assert result.outcome.status == on_disk["status"] == TIMEOUT
    assert on_disk["total_simulations"] == len(rows) == 1
    assert on_disk["total_simulated_minutes"] == 720
    assert rows[0]["simulation"] == "1" and rows[0]["phase"] == "initial"
    assert is_admissible([float(m) for m in rows[0]["meals"].split()])
    assert rows[0]["active"] == "0" and rows[0][EASY.name] == ""
    assert not on_disk["properties"][0]["falsified"]
    assert on_disk["properties"][0]["best_robustness"] is None
    assert not list((tmp_path / "counterexamples").iterdir())


def test_monitor_failure_keeps_row_without_partial_results(tmp_path, monkeypatch):
    # The first monitor would falsify EASY, but the second fails on the same trace.
    bad = default_properties(720)[0]
    original = type(bad).robustness

    def monitor(prop, signals):
        if prop is bad:
            raise RuntimeError("monitor failed")
        return original(prop, signals)

    monkeypatch.setattr(type(bad), "robustness", monitor)
    result = run_campaign([EASY, bad], tmp_path, controller="nominal-basal", log=QUIET)
    rows = read_runs(tmp_path)
    assert result.summary["status"] == ERROR and "monitor failed" in result.summary["error"]
    assert result.summary["total_simulations"] == len(rows) == 1
    assert rows[0]["active"] == "0" and rows[0][EASY.name] == rows[0][bad.name] == ""
    assert not any(p["falsified"] for p in result.summary["properties"])


def test_surrogate_construction_error_is_reported(tmp_path, monkeypatch):
    import falsify

    def broken(*args, **kwargs):
        raise RuntimeError("no surrogate")

    monkeypatch.setattr(falsify, "make_gpr", broken)
    result = run_campaign([EASY], tmp_path, seed=1, log=QUIET, simulator=benchmark_simulator("nominal-basal"))
    on_disk = json.loads((tmp_path / "summary.json").read_text())
    assert result.outcome.status == on_disk["status"] == ERROR
    assert "no surrogate" in on_disk["error"]
    assert on_disk["total_simulations"] == 0
