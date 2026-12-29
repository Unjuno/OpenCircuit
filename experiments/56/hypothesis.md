# Can receiver selection generalize to crossed delimiters?

Use fresh seed 5601. Fit on 128 tables in both colon/comma and
equals/newline formats. Validate on 64 disjoint tables in both formats.
Test the last 256 tables in all four combinations. The two crossed
formats colon/newline and equals/comma have no examples in this fit
or validation. They have appeared in older studies. Fit table-bootstrap
success predictors (ten seeds, standardized logistic C=.1) for raw
14m, 31m, mean, self and transfer. Features are log top confidence
and margin for these five at the first answer token. No punctuation
flag. Default to 14m. Select a margin by validation paired hits summed
across both formats, ties favor abstention then larger threshold.

Primary endpoint is mean paired EM over the two crossed formats.
Require positive simultaneous lower bounds against both donors, mean,
fixed self, fixed transfer and two format rules. Each rule selects the
best of all five paths on validation by matching either the observed
key separator or the row ending. Ties favor lower action index. Use
20,000 paired bootstrap draws by abstract table with Bonferroni 95%
over seven contrasts. Report within-format and observed-format
behavior separately. No post-test retraining.
