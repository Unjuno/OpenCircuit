# Amplification specificity

See [protocol](hypothesis.md) and [reproduction](reproduction.md).
Follow phase 77 with two more ranking paths. First-position gate
features still use only the original five paths. Head 12 masks
channels 0–31 in block 3 and head 13 masks 32–63. Both include
all downstream effects. The scale control multiplies raw logits
before softmax. Four model calls per candidate (14m three times
and 31m once), three candidates, 2,048 queries, input length 22,
three projected positions. No gradients. One CPU thread shares
the machine with phase 79. Audit columns are zero-based.
