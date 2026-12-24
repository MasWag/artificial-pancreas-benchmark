# ConBO-LS integration example

This directory falsifies the [artificial-pancreas benchmark](../../README.md) with
**ConBO-LS**, the conjunctive Bayesian optimization falsifier of the
[Ψ-TaLiRo](https://github.com/cpslab-asu/psy-taliro) team
([ConBO](https://github.com/cpslab-asu/ConBO)). The search is upstream code, unmodified:
`lsemibo.coreAlgorithm.LSemiBOOptimizer(method="falsification_elimination")` run by
psy-taliro 1.0.0b9's `staliro` driver, as in the ARCH-COMP 2024 ConBO scripts. This
directory supplies what those scripts supply for their Simulink models (the model, the
requirement and the GP surrogate), using the benchmark's simulator, controller
checkpoints and RTAMT properties on the reference constrained workload.

| file                             | content                                                                                                                   |
|----------------------------------|---------------------------------------------------------------------------------------------------------------------------|
| `adapter.py`                     | benchmark-independent glue: input parametrization, psy-taliro model, ConBO requirement, budget/timeout guard, `run_conbo` |
| `gpr.py`                         | GP surrogates: CPU equivalent of ARCH-COMP's surrogate, the upstream one (GPU) and ConBO's own; deadline wrapper          |
| `falsify.py`                     | the benchmark-specific part: simulator, result files and command line                                                     |
| `requirements.txt`, `install.sh` | the environment (see below)                                                                                               |
| `ARCH-Comp-2024-Repeatability/`  | git submodule: ARCH-COMP 2024 repeatability package at `537de59` (not modified)                                           |
| `tests/`                         | synthetic orchestration tests, GP tests, cross-environment trace tests and small-budget benchmark tests                   |

## Installation

Initialize the ARCH-COMP 2024 submodule first:

```sh
git submodule update --init examples/conbo-ls/ARCH-Comp-2024-Repeatability
```

Then create the example's own virtual environment:

```sh
sh examples/conbo-ls/install.sh .venv-conbo     # or, by hand:
python3.12 -m venv .venv-conbo
.venv-conbo/bin/pip install -r requirements/py312-lock.txt
.venv-conbo/bin/pip install --no-deps --ignore-requires-python -r examples/conbo-ls/requirements.txt
.venv-conbo/bin/pip install --no-deps -e .
```

The lock file pins the Linux CPU build `torch==2.15.0+cpu`, which has no macOS
wheel; on macOS install `torch==2.15.0` instead (the same version, as for the
reference environment). `install.sh` does this automatically.
Do not install these packages into the Ψ-TaLiRo example's environment: psy-taliro
1.0.0b9 (used by ConBO) and 3.2.0 (used by that example) both provide the `staliro`
package.

### Compatibility

ConBO 532c4cd, psy-taliro 1.0.0b9 and part-x declare Python < 3.11 and numpy < 2,
but the benchmark's controller checkpoints were saved with numpy 2 and **cannot be
loaded with numpy 1.x** (SB3 unpickles numpy-2 objects stored in `model.zip`). The
example therefore runs ConBO in the reference environment (Python 3.12, numpy
2.5), with two adjustments, both outside ConBO's source:

* `adapter.py` restores the numpy-1 aliases `np.alltrue` (= `np.all`) and
  `np.float_` (= `np.float64`), which numpy 2 removed and ConBO still references.
  These are the only numpy-2 incompatibilities in the code that the example executes.
* Everything in `requirements.txt` is installed with `--no-deps
  --ignore-requires-python`, so their declared bounds (Python < 3.11, numpy < 2,
  pandas < 2, rtamt < 0.4, attrs < 22, ...) are not enforced and no package of the
  reference lock changes. pip checks `Requires-Python` even with `--no-deps`, hence
  the second flag.

## Usage

```sh
python examples/conbo-ls/falsify.py --controller ppo --seed 1 --output-dir results/conbo-ls-all
python examples/conbo-ls/falsify.py --properties hyper_300 prolonged_250_120min hypo_70 \
    --controller ppo --seed 1 --timeout 3600 --output-dir results/conbo-ls-selected
```

(with `python` from `.venv-conbo`).

| argument | meaning |
|---|---|
| `--properties NAME ...` | default properties to falsify (default: all six) |
| `--controller` | `rppo` (default, the benchmark's default), `ppo` or `nominal-basal` |
| `--seed S` | seed (≥ 1, default 1; psy-taliro rejects 0) of ConBO's initial design, of psy-taliro's run seed, and of numpy's global and torch's generators |
| `--max-budget N` | SUT simulations for the **whole campaign**, including the initial design (ConBO's `max_budget`; default 1500) |
| `--initial-budget N` | Latin-hypercube initial samples (ConBO's `is_budget`; default 100) |
| `--cs-budget`, `--top-k`, `--R`, `--M` | ConBO's `cs_budget` (1000), `top_k` (3; at least 2, because ConBO-LS pairs the chosen properties), `R` (10), `M` (500) |
| `--gpr` | GP surrogate: `archcomp-cpu` (default), `archcomp` (GPU) or `internal` |
| `--timeout T` | optional campaign-wide wall-clock timeout in seconds (finite and positive) |
| `--output-dir DIR` | result directory |
| `--quiet` | no progress messages |

Invalid arguments, and `--gpr archcomp` without CUDA or without the submodule, are
rejected with a usage error (exit status 2) before any result file is written.
Otherwise the exit status is 1 if the campaign ended with an error (status `ERROR`), else 0.

### Native ConBO-LS configuration and its provenance

The defaults are those of the ARCH-COMP 2024 ConBO runs, in
`ARCH-Comp-2024-Repeatability/ConBOExp/benchmarks/*/run_*.py` (revision `537de59`),
which pin ConBO at `532c4cd`. ConBO-LS is listed under this name, as the Ψ-TaLiRo
team's conjunctive Bayesian optimization entry, in the ARCH-COMP falsification
reports (e.g. *ARCH-COMP 2024 Category Report: Falsification*, EPiC Series in
Computing 103, [doi:10.29007/hgfv](https://doi.org/10.29007/hgfv)).

| parameter | value | ARCH-COMP 2024 |
|---|---|---|
| `method` | `falsification_elimination` | all multi-requirement benchmarks (NNx uses `falsification`) |
| `max_budget` | 1500 | all benchmarks |
| `is_budget` | 100 | all except CCall (200) |
| `cs_budget` | 1000 | all |
| `top_k` | 3 | all |
| `R`, `M` | 10, 500 | `R = 10` except CCall (20); `M = 500` in all |
| `is_type`, `cs_type`, `pi_type` | `lhs_sampling` | all |
| `gpr_model` | ARCH-COMP's `ExternalGPR` (CPU equivalent by default) | `gpr_external.ExternalGPR()` |

`classified_sample_bias=0.8` and `classifier_model=InternalClassifier()` are passed as
in ARCH-COMP but unused by this method. None of these values was tuned for this benchmark.

**GP surrogates.** At ARCH-COMP, ConBO used `ExternalGPR` from
`ConBOExp/benchmarks/gpr_external.py` (a gpytorch GP that requires CUDA), not one of
ConBO's own surrogates.

* `--gpr archcomp-cpu` (default): `gpr.ArchCompCPUGPR`, an independently written
  CPU equivalent. `tests/test_gpr.py` checks that it produces **bit-identical**
  predictions to the upstream class (run on the CPU by a test-only patch of `.cuda()`).
* `--gpr archcomp`: the upstream class, imported unmodified from the submodule;
  requires a CUDA GPU.
* `--gpr internal`: ConBO's own `InternalGPR` (scikit-learn), unmodified.

### Search and property selection (upstream behavior)

1. **Initial design.** `--initial-budget` Latin-hypercube samples, each simulated once.
2. **Iterations.** While at least two selected properties are unfalsified, ConBO
   fits one GP per unfalsified property, chooses `top_k` of them (all, if at most
   `top_k` remain; otherwise sampled with probabilities given by each GP's average
   probability of improving on the best robustness over `cs_budget` LHS points),
   and for every pair of chosen properties maximizes the expected improvement of the
   *minimum* of the two GPs. The candidate with the lowest predicted minimum is
   simulated. When one property remains, ordinary single-GP expected improvement is
   used.
3. **Elimination.** Every simulated trace is monitored against all unfalsified
   properties with the benchmark's `Property.robustness`. A property is falsified by
   the first trace with **strictly negative** robustness (zero is not a
   falsification); ConBO then stops monitoring it and removes it from its surrogate
   models.
4. **Termination.** When all selected properties are falsified, or after
   `--max-budget` simulations in total.

**Differences from the Ψ-TaLiRo example.** That example targets the properties one at a
time with independent DualAnnealing searches and reuses traces across them. ConBO-LS
searches for all properties jointly with shared surrogate data; there is no per-property
budget or `target`/`via` attribution.

## Budget, timeout and simulation accounting

* **One ConBO evaluation is one SUT simulation**, and all robustness values of a
  candidate come from that one trace. `total_simulations` counts the benchmark
  simulations actually run, not monitored properties, surrogate predictions or
  acquisition evaluations. `--max-budget` bounds this count for the whole campaign,
  initial design included; ConBO's own loop and an external check before every
  simulation both enforce it.
* **Timeout.** ConBO has no timeout. The adapter checks the campaign-wide deadline
  before and after every simulation and before and after every GP fit and
  prediction (ConBO predicts at every acquisition-function evaluation). A
  simulation that ends after the deadline is counted but not monitored, so it
  cannot falsify anything; it appears in `runs.csv` with `active` 0 and no
  robustness values. The run then ends with status `TIMEOUT`.
* **Not interruptible.** A single simulation (about 0.3–0.7 s), a single GP fit (about
  1 s with 1500 samples on one CPU core) or prediction, and a few short ConBO steps between
  GP calls. An external hard watchdog should allow for that delay.
* **Early stop.** The campaign stops as soon as all selected properties are
  falsified. Upstream ConBO would otherwise complete its initial design first.
* **Errors.** Exceptions from the simulator, the property monitor, the surrogate or
  ConBO, including while the simulator (controller checkpoint), the surrogate or
  ConBO's optimizer is being built, end the campaign with status `ERROR` and the traceback in `summary.json`.
  They are never counted as falsifications. Falsifications found before the error
  are kept on disk.
* **Statuses:** `ALL_FALSIFIED`, `BUDGET_EXHAUSTED`, `TIMEOUT`, `ERROR`, and
  `RUNNING` while the campaign is in progress.
* **Cost.** ConBO-LS spends most of its time in its acquisition optimization: it
  starts L-BFGS-B ten times from 2000 random candidates for each property pair,
  with finite-difference gradients, so each iteration makes tens of thousands of
  single-point GP predictions. With six properties, an iteration takes about 30 s
  on one CPU core, so a 1500-simulation campaign can take on the order of ten hours.

## Admissible input parametrization

ConBO optimizes 24 variables x_k ∈ [0, 1], mapped to admissible meals exactly as in the
[Ψ-TaLiRo example](../psy-taliro/README.md#admissible-input-parametrization):
`m_k = x_k · remaining_allowance(m_0, …, m_{k-1})`. Each sequence is also checked
with `is_admissible` before simulation.

## Results

`--output-dir` contains:

* `runs.csv`: one row per SUT simulation: simulation number, `phase` (`initial`
  or `bo`), `active` (number of properties monitored on it), meal sequence (exact
  float values) and the robustness of each selected property. A cell is empty once
  the property is falsified (eliminated). A simulation that was counted but never
  monitored (it ended after the deadline, or monitoring failed) has `active` 0 and
  no robustness values, so `runs.csv` always has `total_simulations` rows.
* `summary.json`: the keys of the Ψ-TaLiRo example's summary, plus `conbo` (revision,
  native parameters, surrogate, seed), `versions`, `max_simulations` and `error`.
  Unfalsified properties remain listed with `falsified: false`. The file is
  rewritten after every new falsification.
* `counterexamples/<property>_{meals.json,minutes.csv,outputs.csv}`: the first
  counterexample of each falsified property and its full trace, written from the
  simulated trace (no extra simulation). `meals.json` also records the controller.
* `conbo.log`: ConBO's own console output.

Replay a counterexample with the benchmark's simulator (in any environment with apbench):

```sh
apbench-simulate --meals-json results/conbo-ls-all/counterexamples/hyper_300_meals.json --controller ppo
```

## Tests

```sh
.venv-conbo/bin/pytest examples/conbo-ls/tests
```

The tests skip unless ConBO is installed; each module's docstring states what it covers.
`test_reference_traces.py` compares fixed-input traces and robustness with a committed
fixture and with the reference interpreter (`APBENCH_REFERENCE_PYTHON`, default
`.venv/bin/python`). Regenerate the fixture in the reference environment with
`.venv/bin/python examples/conbo-ls/tests/make_reference.py examples/conbo-ls/tests/reference_traces.json`.

## Known limitations

* ConBO runs outside its declared support (Python 3.12, numpy 2) through the two
  restored aliases. The tests exercise its initial design, pairwise and
  single-property acquisition, and elimination; other upstream code paths (e.g.
  `method="falsification"`, uniform sampling) are not covered.
* ConBO draws from numpy's global random generator in several places. Campaigns are
  reproducible for a fixed seed, package set and platform, but other code in the same
  process that uses `np.random` would change the search.
* GPU (`--gpr archcomp`) results may differ from CPU results in the last bits and
  are not covered by the tests.
* ConBO and the ARCH-COMP repository have no license file, so no part of either is
  copied here.
* No comparative falsification results are reported here. Small-budget runs only
  check the integration.
