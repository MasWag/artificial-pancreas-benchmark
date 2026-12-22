# FalCAuN integration example

This directory demonstrates how to use
[FalCAuN](https://github.com/MasWag/FalCAuN) with the
[artificial-pancreas benchmark](../../README.md). It contains the Jep
initialization script `apbench_sul.py` and the Clojure experiment
`case_study.clj`, together with the meal-input DFA in `admissible_language.clj`.

**Scope.** The Clojure example enforces the reference workload's meal-intake
constraints within its finite input alphabet and checks four of the six default
STL properties using 30-minute interval summaries.

## Python SUL interface

`apbench.falcaun.SUL` follows FalCAuN's `PythonNumericSUL` convention:
`pre()` resets the benchmark, `step([meal])` executes one interval and
returns the six interval outputs as Python floats, `post()` optionally
saves the trace, and `close()` releases the adapter. It wraps the same
`apbench.Benchmark` and controller checkpoints as the standalone
simulation.

The parameterless `SUL()` supports the environment variables
`APBENCH_CONTROLLER`, `APBENCH_PATIENT`, and `APBENCH_SENSOR_SEED`;
`APBENCH_TRACE_DIR` enables trace saving. Each `step([meal])` forwards
a finite real-valued amount in [0, 80] g to the simulator; the SUL
does not impose a finite meal alphabet. The reference workload's
admissibility constraints are defined in the
[main README](../../README.md#meal-inputs-and-admissibility).

## Example setup

Install the benchmark in the Python environment used by Jep. Jep
requires `JAVA_HOME` when building from source.

```sh
pip install -e '.[falcaun]'
export JEP_JAVA_LIBRARY_PATH="$PWD/.venv/lib/python3.12/site-packages/jep"
export PYTHONEXECUTABLE="$PWD/.venv/bin/python"
```

Use a FalCAuN checkout including commit `a683d25e` (composable input
mappers, #452) or later, and build/install its Maven artifacts as
described in the FalCAuN README. The example uses the five-argument
`NumericSULVerifier` constructor accepting an `AdmissibleLanguage`.

From the `example/clojure` directory of a FalCAuN checkout (where
`common.clj` and `project.clj` are located), run:

```sh
export APBENCH_EXAMPLE_DIR=/path/to/artificial-pancreas-benchmark/examples/falcaun
lein exec -p "$APBENCH_EXAMPLE_DIR/case_study.clj"
```

The example generates equivalence tests of up to 24 logical steps by default
(30 minutes each). Set `APBENCH_SIGNAL_LENGTH` to a positive number of steps
to explore other signal lengths, including lengths above 24. The example uses
the following finite input mapping and output thresholds:

```clojure
(import '(net.maswag.falcaun.abstraction ScalarInputMapper))
(def input-mapper (ScalarInputMapper. [0.0 40.0 80.0]))
(def glucose-min-thresholds (mapv #(Math/nextDown (double %)) [54.0 70.0]))
(def output-mapper-reader
  (OutputMapperReader. [[nil] (conj glucose-min-thresholds 250.0) [300.0] [nil] [nil] [nil]]))
```

The minimum-glucose thresholds use the preceding representable doubles so
that FalCAuN's strict `>` comparison expresses the inclusive lower bounds
of 54 and 70 mg/dL for double-valued outputs. A 250 mg/dL minimum threshold
and a 300 mg/dL maximum threshold complete the abstraction for the four STL
properties. Ignoring the other outputs in the mapper keeps the symbolic
alphabet small for LTSmin, while the SUL still returns all six outputs.

The finite alphabet is a FalCAuN configuration choice within the benchmark's
continuous reference input specification. `meal-input-language` builds a
prefix-closed `DFAAdmissibleLanguage` over the mapper's abstract symbols. Each
state tracks total meal intake and the previous three meal amounts. A
transition is available only if the next meal maintains the 80 g per-interval,
120 g rolling four-interval, and 300 g cumulative limits. These intake limits
apply across the entire sequence, including sequences longer than 24 intervals.
The DFA permits arbitrary lengths through zero-meal transitions.

FalCAuN uses `LengthMode.BOUNDED` for genetic algorithm candidates, with
`APBENCH_SIGNAL_LENGTH` as the search bound. A candidate can end earlier if it
has no admissible continuation. In this language, zero meals can always
extend an admissible prefix. Membership queries can execute words of any
admissible length. FalCAuN supplies its reserved undefined output for
inadmissible membership-query suffixes without executing them on the SUL.
Counterexamples therefore contain only executed, admissible meal prefixes.

Set `APBENCH_TRACE_DIR` to save the executed traces for independent
admissibility checks. Use `apbench.admissibility.is_admissible` with
`prefix=True` and explicit `InputConstraints(horizon_steps=max(24, len(meals)))`
to check arbitrary-length traces against the same intake limits. Traces of up
to 24 intervals also meet the length restriction of the reference workload.

Run the DFA boundary tests from the same FalCAuN Clojure directory:

```sh
lein exec -p "$APBENCH_EXAMPLE_DIR/test_admissible_language.clj"
```

## Property and interval semantics

The four formulas in `case_study.clj` concern glucose below 54 mg/dL,
below 70 mg/dL, above 300 mg/dL, and prolonged glucose above
250 mg/dL. They use interval minima or maxima derived from 1-minute
physiological glucose samples; the example does not yet encode the
other two default properties, `recovery_250_to_180_180min` and
`suspend_below_70`.

The benchmark's `glucose_min` and `glucose_max` use the same
right-closed interval convention as FalCAuN's `previous_min` and
`previous_max`: (kΔ, (k+1)Δ]. The initial glucose sample at t = 0 is
retained in the complete trace but is not included in any interval
extremum. For full-trace invariants, the initial sample must therefore
be considered separately; the current four-property example does not
establish equivalence for arbitrary initial states.

Furthermore, time-bounded formulas over 30-minute summaries do not
automatically reproduce formulas on the canonical 1-minute RTAMT
trace. Duration-sensitive requirements may require additional
interval observers and independent equivalence checks.

See the main README for the [full property suite](../../README.md#properties)
and the [constrained input space](../../README.md#admissible-input-sequences-global-constraints).
