# Phase 23 · Crossed table formats

Use 512 seed-23 tables in phase 22 vocabulary, each rendered in order
colon/comma, colon/newline, equals/comma, equals/newline. Pair first
and last queries. Fit on 192 whole tables, validate on 64, test on 256.
Keep the seed-20 calibration bias unchanged. Predict individual query
correctness from both frozen final prompt states via ten bootstrap
logistic fits per action. Route among mean (default), corrected donors
and corrected mean. Tune minimum advantage over mean on validation
paired hits, ties prefer abstention. Compare the same procedure excluding
corrected mean, fixed corrected mean, both corrected donors, both raw
donors, mean, and the fixed rule using corrected mean for comma and
corrected 31m for newline. Require positive simultaneous paired lower
bounds vs all eight and at least one paired hit beyond both raw donors
and mean. Estimate corrected 31m minus corrected 14m margin change from
comma to newline averaged over punctuation. Bootstrap by whole table.
