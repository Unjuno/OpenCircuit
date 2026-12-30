# Continuous mixture diagnostic

[Protocol](hypothesis.md) · [Analysis](analysis.md) · [Replay](reproduction.md)

For every competitor take the difference from the target logit at
each donor. A weight w on 14m must satisfy b + w(a − b) ≤ 1e−6 where
a is the 14m difference and b the 31m difference. Intersect all such
half-lines with [0,1] in float64. Empty intervals have low > high.
Allow head 14 as a whole-query fallback. Per-query mixing requires a
common weight across both tokens. Per-token mixing relaxes even this.
Only the diagnostic uses labels. It never changes decisions.
