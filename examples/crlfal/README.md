# CRLFal integration

This adapter runs the benchmark's Python simulator from CRLFal's MATLAB DDPG
falsification loop. The benchmark controllers (`rppo` and `ppo`) remain the
systems under test; DDPG is the falsification agent. Each agent episode chooses
24 admissible meals, one per 30-minute interval, then checks the completed
12-hour trace with the benchmark's RTAMT property implementation. A property
stops immediately after the first strictly negative RTAMT robustness or after
the configured episode limit. CRLFal's native examples use a 100-episode
limit, which is the default here.

The CAUMON C++ monitor is compiled into a temporary directory. The only
required CRLFal checkout content is its `EfficientCausationMonitor/Online`
source tree; this adapter does not patch or write into that checkout. MATLAB
requires Reinforcement Learning Toolbox and Deep Learning Toolbox. The reported
run used MATLAB R2022b on Linux x86_64 and Python 3.10.12; the included CAUMON
build helper targets MATLAB's Linux g++ MEX toolchain.

## Setup and run

Install the benchmark dependencies in Python, then add the benchmark package to
that environment:

```sh
python -m venv .venv
source .venv/bin/activate
pip install -e .
```

Run from the benchmark root, pointing to MATLAB and the CRLFal source checkout:

```sh
python examples/crlfal/run_crlfal.py \
    --crlfal-dir /path/to/CRLFal \
    --matlab /path/to/matlab \
    --controllers rppo ppo --seeds 1 2 3 --episodes 100 \
    --output-dir /tmp/crlfal-apbench-results
```

`--properties` can select a subset. The runner records one JSONL file and log
per controller/property/seed plus summary CSV and JSON in the requested output
directory. Each row reports `FR` (0 or 1 for this seed), the simulation number
of the first counterexample or the episode cap, and the lowest RTAMT robustness
observed. The benchmark README contains only the summarized result table.

Every candidate action is a fraction in [0, 1] of the remaining meal allowance.
Mapping each choice through `remaining_allowance` enforces the benchmark's
per-meal, rolling two-hour, and total-intake limits by construction. CAUMON
provides the partition reward used by DDPG; a counterexample is accepted only
after RTAMT evaluates the entire trace. This avoids treating a partial prefix
as a benchmark counterexample.

## Results

The campaign used seeds 1, 2 and 3, a maximum of 100 complete traces per
property and seed, and stopped each search after its first RTAMT-confirmed
counterexample. Simulation counts and robustness scores are listed in seed
order. For a falsified seed, the count is the first counterexample simulation;
otherwise it is 100. Robustness is the lowest RTAMT score observed in that
seed's run.

| property | RPPO FR | Simulations (seeds 1, 2, 3) | Robustness (seeds 1, 2, 3) | PPO FR | Simulations (seeds 1, 2, 3) | Robustness (seeds 1, 2, 3) |
|---|---:|---|---|---:|---|---|
| `hypo_54` | 0/3 | 100, 100, 100 | 28.7812, 26.3992, 25.8676 | 0/3 | 100, 100, 100 | 20.2154, 16.4076, 17.4771 |
| `hypo_70` | 0/3 | 100, 100, 100 | 12.7812, 10.3992, 9.8676 | 0/3 | 100, 100, 100 | 4.2154, 0.4076, 1.4576 |
| `hyper_300` | 3/3 | 3, 4, 5 | -14.9921, -41.0270, -43.9657 | 3/3 | 3, 4, 5 | -13.8025, -36.2499, -35.2971 |
| `prolonged_250_120min` | 3/3 | 4, 2, 4 | -63.1553, -24.6617, -15.7351 | 3/3 | 4, 2, 4 | -55.0466, -19.2224, -0.4299 |
| `recovery_250_to_180_180min` | 2/3 | 100, 10, 83 | 40.3054, -14.8362, -20.2846 | 2/3 | 100, 41, 83 | 2.5706, -1.4530, -5.0396 |
| `suspend_below_70` | 0/3 | 100, 100, 100 | 12.7790, 10.2967, 9.8675 | 0/3 | 100, 100, 100 | 4.2130, 0.5060, 1.8078 |
