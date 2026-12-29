# Is damage reversible by flipping the joint correction?

New titles The Count of Monte Cristo and Anna Karenina. Repeat phase
67 pairs and first 256 windows per title. Use phase 68 high-quarter
selection before executing the joint mask. Compare anchor z with
z + d and z − d where d is 0.25 times the joint deletion response.
No fitting. Compute first-target log probability gains g+ and g−.
Half their difference is the directional component. Half their
negative sum is a nonnegative even penalty from log normalization.
Check it against the exact log partition identity. It is not a
performance gain. Report directional component and penalty for high
and low strata. Save exact two-token hits for each sign.

Primary reversal requires both positive first-token gain vs anchor
and positive advantage over the plus sign on high inputs. Independently
test whether penalty is larger on high inputs. Require positive lower
bounds, Bonferroni 95% across three contrasts, 20,000 draws by block
of 16 within each title, pairs kept together, seed 6901. A negative
result for reversal does not identify the cause by itself. Include
per-title results. Same author as one earlier study for Anna Karenina.
