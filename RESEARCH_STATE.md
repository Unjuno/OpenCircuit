# Active autonomous research

The standing goal remains open. Preserve the phase-specific decision
rules, continue after negative results and keep a new book for each
policy change. The phase 10 seed 1201 check reproduced local_both/net.
Phases 11–14 gave no repeatable evidence for conditional cross-width
translation. Phase 15 produced eight exclusive opportunities per book,
though phase 16 showed sensitivity to control choice. Phase 17 achieved
42/1024 by abstaining, against 51 for Pythia 31m, 50 for native routing
and 42 for mean. Phase 18 attributed 13 of 21 oracle rescues to step one.
No general winner or established scaling law.

Use four CPU threads and 16 GiB RAM. See phase 11 for software and
phase 13 for base inputs. Frozen 14m and 31m, also 70m in phase 14.
Greedy two-token exact match from 16 tokens. Treat all books used in
phases 11–19 as exposed. Calibration seeds are not donor replications.
Keep the distinction between actual held-out wins and oracle coverage.

    bash scripts/check_research.sh
    (cd experiments/19 && python -m unittest && python evaluate.py)

See NEXT_TASK.md for next protocol and experiment-level completion criteria.

Phase 19 failed on both books. Centered effects offered 4 and 1
exclusive hits vs 4 and 3 for constant effects. Move to controlled
context retrieval to reduce single-reference ambiguity.

Phases 20–22 used synthetic three-entry tables. Two two-token answers
must both match. Phase 21 found prior subtraction stronger than static
MLP effects on comma tables. Phase 22 changed all key and answer tokens.
Corrected mean reached 92/256 comma and 78/256 newline. Corrected 31m
won newline with 113/256. Format effects and sample differences remain
confounded. No unconditional winner. Treat seeds 20–22 as exposed.
The research objective is active. Run the offline check above then
follow NEXT_TASK. For new experiments use the phase 21 environment.
