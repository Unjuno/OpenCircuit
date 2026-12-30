# Replicate source-only amplification in prose

[Protocol](hypothesis.md) · [Replay](reproduction.md)

A response is the intact 14m logits minus logits with one head
deleted before the output projection, including downstream effects.
Add half to 14m logits. Use head 13 and nearby control 14. Keep 31m
and mean as references. Evaluation follows phase 58 greedy two-token
hits and teacher-forced per-token NLL. The final audit column indicates
whether the first target token appears in the 16-token prompt and is
used for retrospective stratification only. Deduplication also excludes
all stride-18 prompts from phase 58 texts after the line skip.

Four passes per window, three 14m and one 31m. About 1.677 TFLOPs
in dense projections. 44,562,432 frozen parameters. No training.
A deployed self rule would require only the two 14m passes. These
texts may have appeared in pretraining.
