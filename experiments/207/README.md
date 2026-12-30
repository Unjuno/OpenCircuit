# An isolated QK controller
PromptHead copies only 48 embedding rows for the fixed generator
alphabet, first input normalization, rotary operation and query
and key projections of head 3. Reject tokens outside that alphabet.
No value or output projection is required. The independent reference
executes full-width first attention. The 14M and 70M slices contain
14656 and 91264 frozen scalars respectively. The nine fitted
classifier coefficients for each are separate. Slices duplicate
existing parameters during audit. Total original slots 84494336.
Live 70M-slice operation would retain 14067712 recipient slots
plus 91264 donor scalars, nine fitted coefficients, threshold
and mapping metadata. No standalone latency benchmark.

Five greedy output decisions per prompt including live verification.
Approximately 0.757 dense TFLOP across 1280 prompts, including
both first-layer reference projections, both slices and all
recipient branches. Excludes attention products, rotary operations,
normalization and feature extraction.
