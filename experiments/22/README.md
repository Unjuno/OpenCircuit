# Phase 22 · Transfer across synthetic vocabularies

[Protocol](hypothesis.md) · [Reproduction](reproduction.md)

Use the exact same 512 seed-20 calibration prompts as phase 21.
Apply frozen corrections to new seed-22 test tables with lowercase
keys, size and other adjectives, and different nouns. All 48 word
token IDs differ from the calibration vocabulary. The output words
remain present in each table. This tests transfer of a static correction
to a different prompt distribution, not learning unseen model vocabulary.

Same [phase 21 evaluation](../21) and dense forward budgets, with
Bonferroni intervals for 12 contrasts. The prior14 control uses only
14m at inference plus a stored prior derived from 31m. prior31 uses
31m alone with its own prior. Prior direction comes from average
native logits. Its magnitude uses the measured MLP effect norm.
Changing keys and values together limits mechanism attribution.
