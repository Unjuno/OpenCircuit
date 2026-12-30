# Two conflicting displays

Use the same local files and installation as 117. Run here.

    python -m unittest
    python run.py
    python evaluate.py --save
    python evaluate.py

Restart one inference writer to reuse completed batches. Each audit
pair has true-first then true-last order. Columns give exact hits,
exact distractor matches, then the two base mean log probabilities
in display order. Label-free score-copy chooses the higher. The
remaining outputs can fall outside both candidates. Causal checks
give exact greedy match flags without materializing other strings.
There are no free decoded tokens or parameter updates.

Each of 72 prompts uses two nine-token scoring passes and six
32-token causal passes, three vocabulary projections per pass.
Dense projection estimate is 2 × 72 × (210 × 106168320 +
24 × 28311552) or about 3.31 TFLOPs excluding attention products
and nonlinearities. Model slots are tied within each donor.

Phase 122 adds 144 nine-token passes with three output positions
each for distractor ranking, about 0.30 TFLOPs extra (3.61 total).
Within each group the first display in canonical order is true.
Only the four other displays are ranked for dataset construction.
After reversing order the inference baseline scores both displays
without a truth flag. This is an adversarial test of score-copy.
