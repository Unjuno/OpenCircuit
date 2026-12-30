# Frozen head sensitivity on SmolLM2
Use crossed training rows only when their four greedy prefix
tokens are correct. Compute derivatives of summed two-token
negative log likelihood through both month decisions, including
the cache update but holding greedy token IDs fixed. The 30 by 9
matrix averages these derivatives over eligible rows. No weight
or adapter training. No validation labels enter generation.
The selection rule uses a first-order estimate for a finite
intervention, which can fail when the first digit changes.

CSV rows begin with six target IDs and four shared generated
prefix IDs. Training appends two baseline digits. Validation
appends four pairs in lock order (intact, selected, opposite,
random). The lock uses flattened zero-based layer × 9 + head
indices and multipliers. The interval resamples whole tables
and describes variation across inputs for this fixed checkpoint.
