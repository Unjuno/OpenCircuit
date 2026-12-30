# Phase 29 · Unlabelled correction of decision scores

Retrospective method development on exposed phase 25 and 26 data.
Restore the original head ensemble. Estimate per-format, per-query
and per-action average probabilities on phase 23 validation prompts.
Subtract the shift of these averages measured on 64 target tables
without labels. Compare decisions on the remaining 192 tables to
uncorrected overrides, the separator, and subtraction of only global
action shifts. Keep the 0.05 threshold. Require positive hit differences
vs uncorrected on phase 26 and no loss on phase 25 for a promising
development signal. Diagnose override frequency, harms and gains.
Require a fresh vocabulary and unseen tables before making claims.
