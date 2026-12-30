# Phase 33 · Head ablation on matched key types

Use frozen Pythia 14m. Generate independent seed-33 tables with phase
32 number and noun keys. Split by whole ordered triples, 32 screen,
32 selection and 128 test tables. Same colon/comma syntax, different
tables across partitions. Measure changes in reference sequence log
probability from zeroing one pre-projection head at both prediction
positions. Positive means removal helps. Rank all 24 heads by mean
change on number words. Select the best and worst independently from
their respective top three on selection log gain. Break ties by lower ID.
Freeze before test. Record both types throughout.

Test the best removal for improvement and worst removal for damage.
Require signed changes in number-word paired exact match relative to
intact, a random different head and a norm-matched direction control
to have positive simultaneous lower bounds in the specified direction.
Use a seeded random other head per table shared across matched inputs.
For the direction control rotate the removed projected contribution by
one coordinate before subtracting. Also estimate number-word log gain
and the difference vs nouns for each selected head. Ten comparisons,
20,000 paired table resamples, family coverage target 95%. No transfer
claim. No tuning on test.
