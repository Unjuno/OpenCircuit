# Phase 11 pilot complete

Phase 10 seed 1201 reproduced all published local_both/net counts.
Phase 11 found exclusive exact hits but rejected the operational prediction
that these learned selectors beat both donors and mean logits. No general
hypothesis is settled. Best observed Alice policies tied at 55/1024
(fixed attention and native routing). The best Frankenstein method was
31m alone at 47/1024. No proven deployable winner.

One frozen cross-width Pythia pair, shared tokenizer. Pride and Prejudice
1024 translation / 1024 calibration / 512 validation. Alice and Frankenstein
1024 each are retired for optimization. Two generated tokens, exact match.
Four CPU threads, observed process RSS under 1 GiB, allow 16 GiB RAM and
several GB disk for dependencies. See [setup](experiments/11/reproduction.md).

Next from root after setup

    python verify.py && cd experiments/11 && python verify11.py

Then follow [NEXT_TASK](NEXT_TASK.md). Completion requires a new preregistered
holdout, controls, paired intervals, immutable donors and a cost report.
Cross-family replication, longer generation and causal attribution remain open.
