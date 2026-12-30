# Matched decoding comparison

[Protocol](hypothesis.md) and [reproduction](reproduction.md).
Phase 77 prompt construction and path definitions apply. Audit
columns are candidate indices for unrestricted greedy match (−1
means no full candidate), summed log probability ranking and
first-token ranking, followed by gate choice and reference index.
The first-token control copies the entire selected candidate.
Rank ties use the first row. Candidate words at step one must be
distinct. Masking prediction positions in the causal network
preserves earlier scores. No off-path suffixes are recovered.
The same forward passes support all three measurements. The cost
budget matches phase 77. No fitting. A table is the resampling unit.
