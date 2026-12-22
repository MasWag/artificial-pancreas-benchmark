(require '[clojure.test :refer [deftest is run-tests]])
(import '(net.maswag.falcaun.abstraction ScalarInputMapper))
(import '(net.automatalib.word Word))

(load-file "common.clj")
(def example-dir (or (System/getenv "APBENCH_EXAMPLE_DIR") "."))
(load-file (str example-dir "/admissible_language.clj"))

(defn check-meals [amounts]
  (let [mapper (make-mapper (ScalarInputMapper. amounts)
                            (OutputMapperReader. [[0.0]]))
        language (meal-input-language mapper)
        symbols (into {} (for [^String symbol (.constructAbstractAlphabet mapper)]
                           [(first (.mapInput mapper symbol)) symbol]))]
    (fn [meals]
      (.isAdmissible language (Word/fromList (mapv #(symbols (double %)) meals))))))

(deftest reference-alphabet
  (let [admissible? (check-meals [0.0 40.0 80.0])]
    (is (admissible? []))
    (is (admissible? [80 40]))
    (is (not (admissible? [80 80])))
    (is (not (admissible? [40 40 40 40])))
    (is (admissible? [80 0 0 40 80]))
    (is (not (admissible? [0 80 0 40 80])))
    (is (admissible? [80 40 0 0 80 40 0 0 40])) ; 280 g
    (is (not (admissible? [80 40 0 0 80 40 0 0 40 40]))) ; 320 g
    (is (admissible? (repeat 100 0)))
    (is (admissible? (concat (repeat 25 0) [80 40])))
    (is (not (admissible? (concat (repeat 25 0) [80 80]))))
    (is (admissible? (concat [80 40 0 0 80 40 0 0 40] (repeat 40 0))))
    (is (not (admissible? (concat [80 40 0 0 80 40 0 0 40] (repeat 40 0) [40]))))))

(deftest exact-limits
  ;; Include amounts with which the total limit is reachable exactly,
  ;; as well as an amount outside the per-interval range.
  (let [admissible? (check-meals [0.0 20.0 40.0 80.0 100.0])]
    (is (not (admissible? [100])))
    (is (admissible? [80 40 0 0 80 40 0 0 40 20])) ; 300 g
    (is (not (admissible? [80 40 0 0 80 40 0 0 40 20 20])))))

(let [{:keys [fail error]} (run-tests)]
  (when (pos? (+ fail error))
    (System/exit 1)))
