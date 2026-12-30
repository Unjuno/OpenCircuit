# Signed head interventions
months.csv follows run.candidates order, intact then layer, head
and multiplier. smol.csv stores six target then six greedy IDs.
No gradients or model updates. Pythia uses 14,067,712 parameters
and 37 prefill positions plus 73 independent last-position trials
per prompt, about 2.30 dense TFLOP over 1920 examples. SmolLM2
uses 134,515,008 unique parameters, 58 prefill and five decode
positions with six projections per query, about 1.76 dense TFLOP.
Estimates omit attention products and the small numerical audit.
