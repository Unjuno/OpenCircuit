# Position partition
Phase 171 heads 13 and 23 from frozen 14M. Zero their input channels
to the attention output projection before the last token, at the last
token, or everywhere. Add half the intact minus masked final logits to
70M. Compare simultaneous masking against adding the two regional
effects. Prefix products on reference paths recover exact greedy EM.
Also generate all-position continuations freely and check agreement.
Seven prompt tokens and three output tokens throughout.

The offline evaluation makes four 14M passes, one 31M and one 70M
per step over lengths 7,8,8,9,9 including rollout checks. Across
480 prompts this is about 1.423 dense TFLOP including final projections
(2 per MAC, excludes attention products and softmax), 1440 generated
tokens, 114989056 frozen parameters, zero updates.
