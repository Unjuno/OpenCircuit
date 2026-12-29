# Phase 32 · Vary key type

[Protocol](hypothesis.md). Use phase 23 software and donor files.
From experiments/32 run `python run.py` then `python evaluate.py`.
Run the latter alone to recount the audit. Same phase 31 common prior,
projection budget (471.92 GFLOPs), table organization and CPU settings.
Only the key type varies. The runner checks that each substituted token
is distinct from the answer vocabulary and that each prompt and answer
round-trips. No gradients, learned selector or change to donor weights.
Reuses the phase 23 scorer with 128 matched tables. Resample tables
20,000 times. Compare the four key types on the fixed corrected mean.
The key lists are fixed and frequency and pretraining context are not
controlled. Conclusions apply to these lists only.
