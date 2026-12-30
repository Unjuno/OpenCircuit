# Phase 33 · Causal attention-head screen

[Decision rule](hypothesis.md) · [Reproduction](#reproduction)

Each matched template contains three unique key-value entries in
colon/comma format. Counterbalance nouns and number words using the
same mapping as phase 32. No template is shared across the three
partitions. The syntax and vocabulary are shared. The target is the
two-token value for the first and last keys. A paired success requires
all four token IDs. This tests one small raw model, without the prior
correction or ensemble used in phase 32.

Head ID = 4 × zero-based layer + zero-based head. For each of the two
positions predicting the answer, recompute the attention output projection
with one 32-dimensional head set to zero. Preserve the bias. All downstream
computation runs normally. The rotation control subtracts the head's
projected contribution after circularly shifting its coordinates, preserving
its Euclidean norm. This control does not match direction or downstream
effects. Random ablation excludes the selected head and uses a common
choice for all four queries of a table.

Causal teacher forcing gives an exact greedy hit indicator. The first
prediction cannot see the reference. After a first-token mismatch the
whole answer is already wrong. Score log probabilities of both reference
tokens, summed within each question and averaged over the two queries
per table and key type. Selection uses reference scores only in the
development partitions. There is no label-dependent test routing.
selection.json stores mean changes in nats in number, noun order.
The interaction is the change for numbers minus that for nouns.
For worst, signed EM is comparator minus ablated. Log gains always
use ablated minus intact. Confidence intervals are conditional on
one selection, one random control draw and fixed word lists.

## Reproduction

Use the [phase 11 software](../11/reproduction.md). Only the Apache-2.0
EleutherAI Pythia 14m files are required. In experiments/33

    mkdir -p /tmp/14
    for f in config.json model.safetensors tokenizer.json; do
      curl -fsSL https://huggingface.co/EleutherAI/pythia-14m/resolve/main/$f -o /tmp/14/$f
    done
    grep ' /tmp/14/' ../11/inputs.sha256 | sha256sum -c -
    python -m unittest
    python run.py
    python evaluate.py
    python verify.py

Use a clean temporary directory and a single writer. Stop on input
hash mismatch. Restart run.py to reuse complete cached arms. No model
files or private states are published. Only the last two commands
are needed for the tracked count checks.
