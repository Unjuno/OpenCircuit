# Format-specific threshold correction
Treat each prompt family as a known format. Use mean unbounded
scores on 1024 prompt-only calibration examples. All weights and
the reference threshold remain fixed. The reference format has
zero offset by construction, so three scalars change. Adjustment
uses paired format distributions without individual labels or
outcomes. Confirmation uses 2560 prompts, four free decisions
each (two common tokens, intact and suppressed month). Evaluate
each rule from these branches. No 70M calls, 14067712 frozen
slots. About 1.132 dense TFLOP including calibration. Mean estimation
costs approximately 1024 additions and four divisions. Score column
stores logits, unlike the probability column of 203.
