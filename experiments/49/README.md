# Selective reverse transfer in SmolLM2

[Registered rule](hypothesis.md) · [Reproduction](reproduction.md)

Keep phase 47 direction, head, scale, tokenizer and raw prompt. A
feature is the highest log probability or the logit margin to second
place at the first prediction position. Both raw base and transferred
logits supply these. All three passes finish before the gate, so it
does not save donor work. On batch zero replace the teacher-forced
token and require unchanged features. Never route on second-step data.
The policy script reads labels for development only. Choice indices
0 and 3 denote base and transfer.

The paired endpoint requires two exact two-token answers per table.
The audit alternates first and last questions. Each row stores query
exact match and mean NLL per token for each path and four features.
Only the last 512 rows have test decisions. All oracle columns are
retrospective. Model hash order is base then Instruct.

Three passes on each of 896 queries and 16 extra invariance examples
cost approximately 10.77 TFLOPs for dense projections. Both donors
frozen, 269,030,016 total parameter slots. Twenty logistic fits of
five coefficients including bias, plus standardization. Approximate
gradient work is 4 × 256 × 4 FLOPs per logged iteration. Model
weights are unchanged. Two models share ancestry.
