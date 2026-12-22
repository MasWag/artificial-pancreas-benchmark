;; Falsify the artificial pancreas benchmark with FalCAuN (Clojure, Jep-based PythonNumericSUL).
;;
;; Run from FalCAuN's example/clojure directory (for common.clj and project.clj), with
;; the benchmark installed in the Python environment used by Jep:
;;
;;   export JEP_JAVA_LIBRARY_PATH=/path/to/venv/lib/python3.12/site-packages/jep
;;   export PYTHONEXECUTABLE=/path/to/venv/bin/python
;;   export APBENCH_EXAMPLE_DIR=/path/to/artificial-pancreas-benchmark/examples/falcaun
;;   lein exec -p "$APBENCH_EXAMPLE_DIR/case_study.clj"
;;
;; One FalCAuN step = one 30-minute interval. The six outputs are, in order:
;;   signal(0) glucose_end [mg/dL]     signal(3) insulin_dose [U]
;;   signal(1) glucose_min [mg/dL]     signal(4) insulin_max_rate [U/hour]
;;   signal(2) glucose_max [mg/dL]     signal(5) cgm_end [mg/dL]
;; FalCAuN's STL here is over the 30-minute outputs. The per-interval min/max are taken over
;; the 1-minute samples of (kΔ, (k+1)Δ], so the initial sample at t = 0 is in no interval, and
;; these formulas are approximations of, not equivalents to, the 1-minute RTAMT properties.
;;
;; The finite input mapper [0 40 80] is a FalCAuN configuration choice: the SUL accepts any
;; real meal in [0, 80] g. FalCAuN restricts learning to the prefix-closed meal language
;; defined in admissible_language.clj (120 g / 2 h and 300 g total, arbitrary length).

(import '(net.maswag.falcaun.abstraction ScalarInputMapper))
(import '(net.maswag.falcaun.python PythonNumericSUL))
(import '(net.maswag.falcaun.oracle LengthMode))

(load-file "common.clj")
(suppress-logs)

(def example-dir (or (System/getenv "APBENCH_EXAMPLE_DIR") "."))
(load-file (str example-dir "/admissible_language.clj"))
(def signal-length (Integer/parseInt (or (System/getenv "APBENCH_SIGNAL_LENGTH") "24")))
(when-not (pos? signal-length)
  (throw (IllegalArgumentException. "APBENCH_SIGNAL_LENGTH must be positive")))
(def signal-step 1.0)

(def input-mapper (ScalarInputMapper. [0.0 40.0 80.0]))
;; FalCAuN supports > and <=. The preceding representable doubles encode
;; glucose_min >= 54 and >= 70 exactly for the SUL's double-valued outputs.
(def glucose-min-thresholds (mapv #(Math/nextDown (double %)) [54.0 70.0]))
(def output-mapper-reader
  (let [ignore [nil]]
    ;; Split the interval minima and maxima at the four STL thresholds.
    (OutputMapperReader. [ignore (conj glucose-min-thresholds 250.0) [300.0] ignore ignore ignore])))
(def mapper (make-mapper input-mapper output-mapper-reader))

(def stl-list
  (parse-stl-list
   [(str "[] (signal(1) > " (first glucose-min-thresholds) ")") ; no severe hypoglycemia (samples after t = 0)
    (str "[] (signal(1) > " (second glucose-min-thresholds) ")") ; no hypoglycemia (samples after t = 0)
    "[] (signal(2) <= 300.0)"                    ; no glucose above 300 mg/dL (samples after t = 0)
    "! <> ([]_[0,3] (signal(1) > 250.0))"]       ; not 4 intervals (120 one-minute samples) above 250;
                                                 ; the RTAMT property needs 121 samples
   input-mapper
   output-mapper-reader))
(def properties (AdaptiveSTLList. stl-list signal-length))

(def sul (PythonNumericSUL. (str example-dir "/apbench_sul.py")))
(def verifier
  (doto (NumericSULVerifier. sul signal-step properties mapper (meal-input-language mapper))
    (.setTimeout (* 30 60))
    (.addCornerCaseEQOracle signal-length (max 1 (quot signal-length 2)))
    (.setLengthMode LengthMode/BOUNDED)
    (.addGAEQOracleAll signal-length 50000 GASelectionKind/Tournament 200 0.5 0.01)))
(def result (.run verifier))
(print-results verifier result)
(print-stats verifier)
