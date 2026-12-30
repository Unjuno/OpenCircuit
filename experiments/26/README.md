# Phase 26 · Unseen retrieval vocabulary

[Protocol](hypothesis.md) · [Reproduction](reproduction.md)

Reuse phase 25 scoring and phase 23 heads with seed 26 tables. Remap
the sorted IDs within each of the key, adjective and noun columns to
the corresponding 16 entries in vocabulary.py. Check every replacement
against both earlier token sets. New keys mix upper and lower case.
Only the retrieval vocabulary is held out. Donor pretraining may contain
all words. Reconstruct heads on the original fit rows and check the old
validation thresholds. The four-format lookup maximizes paired successes
per format on the original fit data. No new model parameters are learned.

Report paired successes for 256 tables × four formats. Rescue and harm
refer to separator decisions. Bootstrap whole tables with ten adjusted
comparisons. Query IDs in choices.csv refer to audit column indices.
The ten seed counts share the same tables. This uses the same 768.47
GFLOPs forward and approximately 3.06 GFLOPs head reconstruction
estimates as phase 25, excluding normalization and optimizer line search.
