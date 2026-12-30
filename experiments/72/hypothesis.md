# What fraction of the incremental opportunity is realized?

Secondary diagnostic registered before observing phase 71 results.
Hold the phase 71 book, incumbent and to70 action fixed. Reconstruct
the retrospective two-action ceiling per query, distinct from the
seven- and eight-action ceilings. Compare the learned override with
two parameter-free controls choosing to70 only when its first-step
top log probability or its margin strictly exceeds the incumbent's.
Compare to a third control ranking the log probability advantage and
taking the same number of overrides within each block of eight queries
as the learned rule. This offline control needs the full block of
scores but no labels. Break ties by row order. No additional fitting.

Require positive simultaneous lower bounds for learned paired gains
against all three controls and incumbent (20,000 underlying table
resamples, seed 7201, Bonferroni 95%). Report net opportunity fraction
relative to the two-action ceiling, two event AUC/AP and Brier scores,
and conditional breakdown by first-token disagreement. The oracle uses
labels and cannot choose actual paths. These are secondary analyses,
not an independent replication of phase 71.
