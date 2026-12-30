# Phase 23 · Hold the table fixed and change formatting

[Protocol](hypothesis.md) · [Reproduction](reproduction.md)

Generate seed 23 with the phase 22 vocabulary. Take 512 distinct tables
and cross key punctuation (colon or equals) with entry boundary (comma
or newline). Each group of eight audit rows contains the four formats
in the order in results.csv, with first and last queries in each format.
Keep phase 20's 512 correction-estimation prompts. The first 192 new
tables fit the router, 64 select the margin, and 256 are test only.

Recompute the phase 21 prior. Use it to correct logits from 14m, 31m
or their average. Each action and the uncorrected mean gets a logistic
head (C=0.01) over concatenated normalized final prompt states from
both networks. Standardize on fit rows. Average ten head predictions
from resamples of entire fit tables. Pick the action with maximum
predicted two-token correctness unless its advantage over mean fails
to exceed the selected margin. The single-donor comparison removes
corrected mean but retains the same mean fallback and both feature
sources. Validation optimizes paired hits and breaks ties toward more
abstentions and then higher margins. The two queries can choose different
actions. Neither query sees the other's answer. The feature invariance
assertion replaces the first reference token in batch zero. Scoring
uses the exact greedy hit shortcut documented in phase 13.

Report paired hits out of 256 per format, 1024 total. Group the four
format differences by table before resampling. The interaction measures
how much the corrected 31m minus corrected 14m accuracy gap changes
from comma to newline, averaged over colon and equals. Use 20,000
resamples of 256 whole test tables and Bonferroni intervals for eight
policy comparisons and this interaction. Calibration seeds share the
same test tables and margin. Synthetic retrieval does not establish
open-ended generation performance.

The 44,562,432 donor parameters remain frozen. Store 100,608 prior
values plus 15,400 logistic coefficients (including intercepts) and
standardization statistics. Count 4 × 1536 × 384 gradient FLOPs per
reported solver iteration, excluding line searches. Approximate dense
forward FLOPs using 72 square projections per backbone token and
two last-position vocabulary projections per model. Prior estimation
uses only the receiver with three heads. Evaluation runs both donors
even for the single-donor selector. No latency advantage is claimed.
