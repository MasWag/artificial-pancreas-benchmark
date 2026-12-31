# FlexiFal DTFal integration

This example runs FlexiFal's **DTFal** engine against the benchmark's Python
simulator, controller checkpoints and RTAMT properties. The DTFal search remains
in the FlexiFal checkout; this directory provides the `APBENCH` connector,
admissible input mapping and result writer.

FlexiFal's current command-line entry point supports `HA` and `MATLAB`. Apply
the small extension below to add `APBENCH` as a third DTFal system type. The
launcher supplies this directory and the benchmark package on `PYTHONPATH`.

## Setup

Use Python 3.10.12, matching the environment used for the reported run. The
requirements file below pins its main simulator, controller and DTFal packages.
FlexiFal's MATLAB/XSpeed dependencies are not used by the `APBENCH` route.

From the benchmark root:

```sh
python3.10 -m venv .venv
source .venv/bin/activate
pip install -r requirements/flexifal-py310.txt
pip install --no-deps -e .
```

From the benchmark root, apply the CLI change to a FlexiFal checkout:

```sh
patch -d /path/to/FlexiFal -p1 < /path/to/artificial-pancreas-benchmark/examples/flexifal/flexifal-apbench.patch
```

The adapter itself stays in this benchmark repository. Keep both checkouts
available when launching it.

## Run and reproduce the results

After setup and patching FlexiFal, run these commands from the benchmark root.
They run all six properties for seeds 1, 2 and 3 against both controllers,
stopping each property at its first validated counterexample or after 1500
simulations:

```sh
python examples/flexifal/run_repeated.py \
    --flexifal-dir /path/to/FlexiFal-apbench \
    --controller rppo --seeds 1 2 3 --max-simulations 1500 \
    --initial-traj 20 --ran-simu 10 --retrain 148 --ce 1 \
    --output-dir results/flexifal-rppo-1500-seeds123

python examples/flexifal/run_repeated.py \
    --flexifal-dir /path/to/FlexiFal-apbench \
    --controller ppo --seeds 1 2 3 --max-simulations 1500 \
    --initial-traj 20 --ran-simu 10 --retrain 148 --ce 1 \
    --output-dir results/flexifal-ppo-1500-seeds123
```

`FR` is the number of falsified runs out of three. The simulation counts are
the first-counterexample simulation when falsified, or 1500 when the search
reached its cap. Robustness is the best RTAMT robustness in each seed run;
negative values indicate counterexamples. The README reports the campaign
metrics; generated run artifacts are not included in this repository. Running
the command creates them under `--output-dir`. For new campaigns,
`--max-simulations` defaults to 100.

| argument | meaning |
|---|---|
| `--flexifal-dir` | modified FlexiFal checkout containing `source/FlexiFal.py` |
| `--properties NAME ...` | default benchmark properties to target (default: all six) |
| `--controller` | `rppo` (default), `ppo` or `nominal-basal` |
| `--max-simulations` | maximum SUT simulations per property (default 100) |
| `--initial-traj` | random initial training trajectories per property (default 20) |
| `--ran-simu` | candidate simulations sampled from DTFal leaf ranges per retraining iteration (default 10) |
| `--retrain` | maximum decision-tree retraining iterations (default: enough rounds to use the simulation budget) |
| `--ce` | number of validated counterexamples before stopping a property (default 1) |
| `--seed` | random seed for repeatable initial and leaf-range sampling; changing it explores a different candidate sequence (default 1) |
| `--seeds` | independent repeatable runs for `run_repeated.py` (default 1, 2, 3) |
| `--output-dir` | directory for results (default `results/flexifal-<controller>-100`) |

Each search targets one property, consistent with FlexiFal DTFal's one-specification
workflow. It begins with random training trajectories, fits the FlexiFal
`DecisionTreeRegressor`, selects negative-robustness leaves (or the leaf with the
lowest predicted robustness), samples those leaf input ranges, validates each
candidate on the benchmark simulator, and retrains until a counterexample or the
configured budget is reached. A counterexample is accepted only when the
benchmark's RTAMT robustness is strictly negative.

The optimizer works on 24 values `x_k` in `[0, 1]`; each is mapped sequentially
to `m_k = x_k * remaining_allowance(previous meals)`. This keeps every DTFal
candidate within the reference meal constraints.

## Six-property results by controller

Both tables use the same settings: seeds 1, 2 and 3, 20 initial trajectories,
10 DTFal candidates per retraining round, and a maximum of 1500 simulations per
property per seed. `FR` is the number of seed runs with a validated
counterexample out of three. The simulation count is where a counterexample was
found, or 1500 when no counterexample was found. Robustness is the best RTAMT
score for that seed. Values are listed in seed order.

### RPPO

| property | FR | Simulations (seed 1, seed 2, seed 3) | Robustness (seed 1, seed 2, seed 3) |
|---|---:|---:|---:|
| `hypo_54` | 0/3 | 1500, 1500, 1500 | 27.23, 24.71, 27.75 |
| `hypo_70` | 0/3 | 1500, 1500, 1500 | 11.26, 8.75, 11.73 |
| `hyper_300` | 3/3 | 4, 4, 6 | -7.01, -1.24, -7.11 |
| `prolonged_250_120min` | 3/3 | 1, 3, 2 | -17.94, -9.11, -1.22 |
| `recovery_250_to_180_180min` | 2/3 | 53, 6, 1500 | -2.55, -7.57, 2.03 |
| `suspend_below_70` | 0/3 | 1500, 1500, 1500 | 11.26, 8.75, 11.73 |

### PPO

| property | FR | Simulations (seed 1, seed 2, seed 3) | Robustness (seed 1, seed 2, seed 3) |
|---|---:|---:|---:|
| `hypo_54` | 0/3 | 1500, 1500, 1500 | 17.18, 16.39, 17.23 |
| `hypo_70` | 0/3 | 1500, 1500, 1500 | 0.63, 0.77, 0.92 |
| `hyper_300` | 3/3 | 31, 10, 6 | -7.14, -0.53, -0.46 |
| `prolonged_250_120min` | 3/3 | 1, 4, 3 | -11.87, -18.89, -14.20 |
| `recovery_250_to_180_180min` | 1/3 | 725, 1500, 1500 | -2.81, 1.13, 19.30 |
| `suspend_below_70` | 0/3 | 1500, 1500, 1500 | 0.98, 0.83, 0.83 |

The runs used Python 3.10.12, NumPy 2.2.6, pandas 2.2.3,
SciPy 1.15.3, RTAMT 0.4.10, scikit-learn 1.5.1, PyTorch 2.8.0 and the pinned
Simglucose revision.

### Single-seed trials with larger initial sampling

These trials used seed 1, 500 initial trajectories, batches of 200, and stopped
at the first counterexample or 1500 simulations per property. `FR` is out of
one run. The simulation count is the first counterexample or the cap when no
counterexample was found; robustness is the best RTAMT score.

#### RPPO

| property | FR | Simulations | Robustness |
|---|---:|---:|---:|
| `hypo_54` | 0/1 | 1500 | 24.9240 |
| `hypo_70` | 0/1 | 1500 | 8.9240 |
| `hyper_300` | 1/1 | 4 | -7.0132 |
| `prolonged_250_120min` | 1/1 | 1 | -17.9440 |
| `recovery_250_to_180_180min` | 1/1 | 62 | -15.7541 |
| `suspend_below_70` | 0/1 | 1500 | 8.9240 |

Reproduce this trial from the benchmark root with:

```sh
python examples/flexifal/run_repeated.py \
    --flexifal-dir /path/to/FlexiFal-apbench \
    --controller rppo --seeds 1 --max-simulations 1500 \
    --initial-traj 500 --ran-simu 200 --retrain 5 --ce 1 \
    --output-dir results/flexifal-rppo-1500-seed1-initial500-batch200
```

#### PPO

| property | FR | Simulations | Robustness |
|---|---:|---:|---:|
| `hypo_54` | 0/1 | 1500 | 16.8843 |
| `hypo_70` | 0/1 | 1500 | 0.5093 |
| `hyper_300` | 1/1 | 38 | -12.4659 |
| `prolonged_250_120min` | 1/1 | 1 | -11.8745 |
| `recovery_250_to_180_180min` | 1/1 | 76 | -14.5549 |
| `suspend_below_70` | 0/1 | 1500 | 0.6091 |

Reproduce this trial from the benchmark root with:

```sh
python examples/flexifal/run_repeated.py \
    --flexifal-dir /path/to/FlexiFal-apbench \
    --controller ppo --seeds 1 --max-simulations 1500 \
    --initial-traj 500 --ran-simu 200 --retrain 5 --ce 1 \
    --output-dir results/flexifal-ppo-1500-seed1-initial500-batch200
```
