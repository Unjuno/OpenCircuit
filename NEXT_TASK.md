# Phase 33 · Discover which attention heads affect retrieval

    bash scripts/check_research.sh && mkdir -p experiments/33

Use phase 23 Pythia files, fresh matched noun and number-word tables
and disjoint development, selection and evaluation templates. Register
a budgeted head intervention screen and failure conditions. Measure
the change in target log probability when removing each selected head
before the attention output projection, and record conditional effects
by input type. Choose heads from development effects only. Compare to
random heads, unchanged models and a matched magnitude control. Evaluate
paired exact retrieval on unused tables with simultaneous intervals,
rescue and harm. A head helping within its own model is insufficient
evidence for cross-model reuse. Test transfer separately if warranted.
Archive code and decisions and update the next falsification.
