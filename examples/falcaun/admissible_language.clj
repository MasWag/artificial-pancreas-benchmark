(import '(net.automatalib.automaton.fsa.impl CompactDFA))
(import '(net.maswag.falcaun.abstraction SignalDiscretizer))
(import '(net.maswag.falcaun.oracle DFAAdmissibleLanguage))

(defn meal-input-language
  "The prefix-closed meal language with reference intake limits and arbitrary length."
  [^SignalDiscretizer mapper]
  (let [alphabet (.constructAbstractAlphabet mapper)
        ;; Convert the mapped doubles exactly, as apbench.admissibility does.
        meals (for [^String symbol alphabet]
                [symbol (BigDecimal. (double (first (.mapInput mapper symbol))))])
        dfa (CompactDFA. alphabet)
        initial (.addInitialState dfa true)
        initial-key [0M [0M 0M 0M]]]
    ;; States record total intake and the previous three meals, padded with
    ;; zeros initially. Reuse states across lengths, including zero-meal cycles.
    (loop [states {initial-key initial}
           pending [initial-key]]
      (if (empty? pending)
        (DFAAdmissibleLanguage. dfa)
        (let [[total recent :as key] (peek pending)
              state (get states key)
              [next-states next-pending]
              (reduce
               (fn [[states pending] [symbol meal]]
                 (let [next-total (+ total meal)]
                   (if (and (<= 0M meal 80M)
                            (<= (+ (reduce + recent) meal) 120M)
                            (<= next-total 300M))
                     (let [next-key [next-total (conj (subvec recent 1) meal)]
                           existing (get states next-key)
                           target (or existing (.addState dfa true))]
                       (.addTransition dfa state symbol target)
                       (if existing
                         [states pending]
                         [(assoc states next-key target) (conj pending next-key)]))
                     [states pending])))
               [states (pop pending)] meals)]
          (recur next-states next-pending))))))
