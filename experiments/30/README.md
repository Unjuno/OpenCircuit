# Phase 30 · Fourth vocabulary confirmation

[Protocol](hypothesis.md). Use [phase 29](../29) score adjustment with
seed 30 English number words as keys and 32 new answer words, checked
against the previous three vocabularies. The first 512 queries estimate
mean utility changes and the remaining 2048 evaluate policies. Inference
reads native prompt states and declared query positions, never correctness.
The offline audit includes the adaptation queries for transparency.
All gains and losses refer to unadjusted hybrid (original). Bootstrap
256 test tables with all four formats together. One simultaneous family
of eleven policy contrasts. Each table requires both answers correct
within a format.

Use phase 23 software, inputs and local states.npz. From experiments/30

    export OPENBLAS_NUM_THREADS=1
    python -m unittest
    python run.py
    python evaluate.py

Reuse phase 23 single-writer restart conventions. Approximate dense
forward cost is 916.75 GFLOPs with 512 prior-estimation prompts, 2560
new prompts plus a 32-query invariance check. Head reconstruction
repeats the same 3.06 GFLOPs. No gradient updates from the new data.
