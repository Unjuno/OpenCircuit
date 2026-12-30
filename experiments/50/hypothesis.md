# Can mixed training repair the format reversal?

Exploratory paired replay of exposed phase 48. Four shuffled folds by
abstract table (seed 50). In each fold hold out 128 tables in both
formats. Use the next fold cyclically for validation and the other
256 tables for fitting. Use the 128 lowest shuffled validation indices
in each format, all validation tables. Keep training volume constant
at 256 format-table instances. Compare colon only with 128 plus 128
disjoint tables in two formats. Use phase 39 success logits with ten
bootstrap fits. Compare fixed 14m fallback at 0.10 to zero margin,
and a gate restricted to native actions with zero margin. No format
indicator. Include a baseline choosing a single donor or mean by
format on validation. Validation also selects a common margin from
the original grid maximizing pooled pair hits. Threshold ties favor
more abstention then larger threshold.

Primary diagnostic is mixed zero margin vs colon-only zero margin on
equals/newline. Require positive paired point difference there and
no pooled loss vs the validation format baseline. These are descriptive
cross-fit results. Training sets overlap across folds. Do not infer
confirmatory significance. Test promising rules on a fresh book.
