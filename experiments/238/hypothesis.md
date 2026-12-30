# Demonstration sensitivity
Freeze phase 235 joint and top-head-only on Instruct. Use seeds
23801–23810 to generate ten distinct demonstration blocks, each
with two plain and two carry examples and eight new test queries
per stratum. No unordered pair reuse across blocks or prior splits.
Compare joint to intact and top head. Require both paired 97.5%
interval lower limits above zero (20000 block bootstrap draws,
23811) and a strict gain over intact in at least seven blocks.
Report per-block range, mean, median, SD and success rate. Each
block changes both queries and examples. This tests transport,
not a causal estimate of demonstration effects alone.
