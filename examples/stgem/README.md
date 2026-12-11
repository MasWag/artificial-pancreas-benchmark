# stgem integration example

This directory falsifies the [artificial-pancreas benchmark](../../README.md)
with [stgem](https://github.com/stgem2/stgem) 2.1.2 and its
[OGAN](https://doi.org/10.1007/s10515-025-00503-x) test suite generator
(online generative adversarial networks). It runs the reference constrained
workload (24 × 30-minute admissible meal inputs) on the benchmark's own
simulator, controller checkpoints and RTAMT properties: OGAN learns from the
benchmark's RTAMT robustness, which also decides falsification. The stgem
interface is kept thin: the input features, a system under test and stgem's
OGAN test suite generator.

| file | content |
|---|---|
| `falsify.py` | the stgem-specific part: input features, model, OGAN parameters, campaign and command line |
| `apbench_common.py` | the benchmark side, independent of stgem (the same code as in the [Ψ-TaLiRo example](../psy-taliro/README.md)): admissible input parametrization, simulation, property specifications, property selection, result files and report |
| `trace_reuse.py` | generic falsification loop (independent of the benchmark): targets the selected properties in turn with stgem test suite generators and checks every simulated trace against all of them |
| `tests/` | synthetic orchestration tests and small-budget benchmark tests |

## Installation

The example needs stgem 2.1.2 or later. Install stgem **without its
dependencies**: stgem's dependencies `torch~=2.2`, `numpy<2`, `pandas~=2.2`
and `tensorflow~=2.16` conflict with the benchmark's lock file, and
`antlr4-python3-runtime==4.13.0` conflicts with the 4.7 runtime that RTAMT
needs. This example uses only
stgem's search components (features, limits, SUT and monitor interfaces, the
OGAN test suite generator), which run with the locked versions and need only
four packages beyond the lock file:

```sh
pip install -r requirements/py312-lock.txt -r examples/stgem/requirements.txt
pip install --no-deps "stgem>=2.1.2"
pip install --no-deps -e .
```

On an existing benchmark installation (`pip install -e '.[test]'`), the first
command can be replaced by `pip install -r examples/stgem/requirements.txt`.

stgem can also be installed from either of its repositories, which have the
same history: [GitHub](https://github.com/stgem2/stgem) or
[GitLab](https://gitlab.abo.fi/stc/stgem2), for example at `main` (or at
the commit of a release, 2.1.2 or later):

```sh
pip install --no-deps "stgem @ git+https://github.com/stgem2/stgem.git@main"
pip install --no-deps "stgem @ git+https://gitlab.abo.fi/stc/stgem2.git@main"
```

## Usage

A campaign targets every default property
(`apbench.properties.default_properties()`), or the subset given with
`--properties`, in order. Falsifying a single property is a campaign with one
property.

```sh
python examples/stgem/falsify.py --controller rppo \
    --iterations 1500 --seed 1 --output-dir results/stgem-all
python examples/stgem/falsify.py --properties hyper_300 prolonged_250_120min hypo_70 \
    --iterations 1500 --seed 1 --output-dir results/stgem-selected
python examples/stgem/falsify.py --properties hyper_300 \
    --iterations 1500 --seed 1 --output-dir results/stgem-hyper
```

| argument | meaning |
|---|---|
| `--properties NAME ...` | default properties to falsify, in order (default: all default properties) |
| `--controller` | `rppo` (default), `ppo` or `nominal-basal` |
| `--iterations N` | SUT executions (= simulations) **per targeted property** (default 1500, the per-property budget customary in ARCH-COMP falsification); at least 20 with the default random proportion |
| `--seed S` | stgem seed, ≥ 0 (default 1). Every targeted search uses this seed |
| `--preset` | stgem OGAN parameter preset: `default` (default), `default_lhs` or `arch23_lhs` |
| `--random-proportion P` | share of each search's budget used for the initial random search (default 0.05, i.e. 75 of 1500 executions) |
| `--scale R` | robustness mapped to the goal value 1 (default 100) |
| `--timeout T` | optional campaign-wide timeout in seconds |
| `--output-dir DIR` | result directory |

## Search and stopping behavior

The selected properties are targeted one at a time, in the given order:

1. The first property that is not yet falsified is targeted by a fresh stgem
   `OGAN_TestSuiteGenerator` seeded with `--seed`, whose goal is the
   robustness of that property only. The first 5% of the budget
   (`--random-proportion`) is uniform random search (Latin hypercube with the
   `_lhs` presets); then OGAN models (dense networks, as the inputs are static)
   are trained after each execution and generate the next test. The example
   changes three more preset parameters (see
   [OGAN settings](#ogan-settings)): the rejection-sampler coefficient is
   0.999 instead of 0.95, both networks have three hidden layers of 512
   neurons instead of 128, and the generator's learning rate is 10⁻³
   instead of 10⁻⁴.
2. Every simulated trace is monitored against **all** selected properties that
   are not yet falsified. A property is falsified by the first trace with
   strictly negative robustness; zero robustness is not a falsification.
   Falsifications of other properties are recorded immediately (`via: reuse`).
3. A property falsified this way is never targeted (`target_status: skipped`).
4. When a search ends, the next unfalsified property is targeted. No generator
   state (data or models) is shared between searches.
5. The campaign ends when all selected properties are falsified, all searches
   have used their budgets, or the timeout expires.

Each targeted search uses the stgem limit
`ExecutionCount(iterations) & CriticalTestCount(1)`, so it stops at the
execution that falsifies its target. Each trace counts as one SUT simulation,
however many properties are monitored on it.

### Robustness, verdict and the stgem goal

**Verdict.** A property is falsified iff `Property.robustness` of the
benchmark (RTAMT, 1-minute samples, finite-trace semantics) is negative on the
simulated trace; this raw robustness is what the result files report.

**Goal.** stgem's generators learn from goal values in [0, 1], and count a test
as critical when the value is 0. The goal of the targeted property is its
RTAMT robustness ρ mapped by min(1, max(ρ/R, 10⁻¹²)) for ρ ≥ 0 and 0 for
ρ < 0, with R = `--scale` (default 100: the glucose margins of the default
properties are tens of mg/dL). The goal is 0 exactly when the property is
falsified, so zero robustness is not critical and the search stops exactly at
a falsification.

**Budgets.** `--iterations` bounds each targeted search, so a campaign with
several properties may use up to (number of targeted properties) × `--iterations`
simulations. The actual number of unique simulations is reported as
`total_simulations`. The timeout is checked before and after each simulation, and
a simulation that ends after the timeout is counted but cannot falsify anything.
Time spent training OGAN models counts toward the wall-clock time and the timeout.

## OGAN settings

stgem's `default` OGAN preset does not falsify `hypo_70` and
`suspend_below_70` for `ppo` (0 of 6 and 0 of 3 seeds). The code changes
three parameters of the preset (`OBJECTIVE_COEF`, `HIDDEN_NEURONS` and
`GENERATOR_LR` in `falsify.py`):

- **Rejection-sampler coefficient 0.999** (preset 0.95). OGAN draws tests
  from its generator and accepts one once its predicted goal value is at most
  a threshold that starts at 0.05 and is relaxed after every draw by this
  factor; among the drawn tests, it executes the one with the best prediction.
  The goal values of the hard hypoglycemia properties are about 0.01–0.1, so
  with 0.95 almost the first drawn test is accepted. With 0.999, OGAN
  executes the best of many candidates.
- **Hidden layers 512, 512, 512** for the generator and the discriminator
  (preset 128, 128, 128).
- **Generator learning rate 10⁻³** (preset 10⁻⁴).

These values were chosen by falsification rate, then by the number of
simulations, on `hypo_70` and `suspend_below_70` for `ppo` (1500 simulations,
6–12 seeds per setting, on two machines).

## Admissible input parametrization

The stgem input is a feature vector of 24 `Real` features x_k ∈ [0, 1]
(values outside are clipped), which are mapped sequentially to meals

```math
u_k=\min\left(80,\;120-\sum_{i=\max(0,k-3)}^{k-1}m_i,\;300-\sum_{i=0}^{k-1}m_i\right),
\qquad m_k = x_k u_k .
```

`u_k` is `apbench.admissibility.remaining_allowance`, computed exactly and
rounded down, so every candidate is admissible; each sequence is also checked with
`is_admissible` before simulation. Meal sizes are continuous.

This is the same parametrization as in the [Ψ-TaLiRo example](../psy-taliro/README.md). It
shapes the generator's search space (for example, x_k = 1 exhausts the
allowance) and does not reproduce the input distribution of the random baseline
(`apbench-random-falsify`).

## Results

`--output-dir` contains:

* `runs.csv`: one row per SUT simulation: simulation number, targeted property,
  meal sequence (exact float values) and the raw robustness of each selected
  property. A cell is empty when the property was not monitored because it was
  already falsified.
* `summary.json`: selected properties, controller and simulator
  configuration, stgem version, generator settings (preset, random
  proportion, rejection-sampler coefficient, hidden layers, generator learning
  rate, budget, seed), goal (robustness
  scale), timeout, input constraints and parametrization, total
  simulations, total simulated minutes, wall-clock time and campaign status
  (`ALL_FALSIFIED`, `BUDGET_EXHAUSTED` or `TIMEOUT`). For each property: name,
  formula, `falsified`, best robustness observed, first falsifying simulation
  and its elapsed time, `via` (`target` or `reuse`), simulations and time spent
  targeting it, and `target_status` (`falsified`, `budget`, `skipped`,
  `timeout`, `not_reached`).
* `counterexamples/<property>_{meals.json,minutes.csv,outputs.csv}`: the first
  counterexample of each falsified property and its full trace, written from the
  simulated trace (no extra simulation).

Replay a counterexample with the benchmark's simulator:

```sh
apbench-simulate --meals-json results/stgem-all/counterexamples/hyper_300_meals.json --controller rppo
```

Campaigns are reproducible: the same seed and arguments give the same
`runs.csv` on the same platform (stgem makes PyTorch deterministic).

## Falsification results

The table lists which default properties this script falsifies with its
defaults: 1500 executions per property, the `default` OGAN preset with 5%
initial random search, the [OGAN settings](#ogan-settings) above and
robustness scale 100. It covers both neural controllers and seeds 1–3. Each cell is one campaign with a single property
(`--properties`), so no trace is reused from another property's search:

```sh
for c in rppo ppo; do for s in 1 2 3; do
  for p in hypo_54 hypo_70 hyper_300 prolonged_250_120min \
           recovery_250_to_180_180min suspend_below_70; do
    python examples/stgem/falsify.py --properties $p --controller $c \
        --iterations 1500 --seed $s --output-dir results/table/${c}_${p}_${s}
  done
done; done
```

The 36 campaigns are independent and can run in parallel. A falsified cell
gives the number of falsified seeds and, for seeds 1, 2, 3, the simulation at
which the first counterexample was found. Otherwise it gives the lowest
robustness observed over the three seeds (1500 simulations each).

| property | `rppo` | `ppo` |
|---|---|---|
| `hypo_54` | 0/3 (best 22.91) | 0/3 (best 16.16) |
| `hypo_70` | 0/3 (best 7.41) | **3/3** (208, 142, 1205) |
| `hyper_300` | **3/3** (15, 14, 1) | **3/3** (15, 33, 33) |
| `prolonged_250_120min` | **3/3** (2, 3, 1) | **3/3** (2, 3, 1) |
| `recovery_250_to_180_180min` | **3/3** (76, 86, 83) | **3/3** (77, 148, 84) |
| `suspend_below_70` | 0/3 (best 7.41) | **2/3** (1385, 142, –) |

The first 75 executions are uniform random search, so the counterexamples of
`hyper_300` and `prolonged_250_120min` come from random search, and all
others were generated by OGAN. All 23 counterexamples replay exactly with the
benchmark's simulator and are admissible. Every property known to be
falsifiable (see
[Known falsifiability](../../README.md#known-falsifiability)) is falsified;
`suspend_below_70` for `ppo` with seed 3 gets within 0.9 mg/dL.

The initial random search matters too: with the preset's 25%
(`--random-proportion 0.25`, measured with the preset's other settings),
OGAN starts after 375 executions, and the `recovery_250_to_180_180min`
counterexamples were found at simulations (346, 187, 91) for `rppo` and
(346, 403, 400) for `ppo`, against about 80 with 5%.

These results were obtained on macOS (Apple M5 Pro, Python 3.12, the lock
file with the macOS build of torch 2.15.0, stgem 2.1.2). A campaign that uses
its whole budget took about 25 minutes on one CPU core, OGAN training
included (simulations take about 0.2 s here), and up to 50 minutes with 15
campaigns in parallel.

OGAN's networks are trained with floating-point arithmetic that differs
slightly between CPUs, so on another machine OGAN generates different tests
after the initial random search.

## Tests

```sh
pytest examples/stgem/tests
```

Run each example's tests separately (`pytest examples/psy-taliro/tests`,
`pytest examples/stgem/tests`); the two examples use the same module names.

The tests cover the orchestration on synthetic models:
- the goal values (zero exactly at falsification, linear and clipped);
- trace reuse, incidental falsification and skipping;
- simulation accounting;
- zero robustness;
- budget and timeout;
- equivalence with a native stgem OGAN run.

They also cover the benchmark integration:
- the deterministic, admissible parametrization and its stgem features;
- robustness equality with the benchmark's RTAMT robustness;
- the initial random-search proportion;
- counterexample replay;
- seed reproducibility, including trained OGAN models;
- both neural controllers;
- the command line.

All of these run with small budgets.
