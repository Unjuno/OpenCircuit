# Joint selection
Use all 192 seven-token contexts from phase 150 and three reference
steps. For every step run 70M once and 14M sixteen times (intact,
five last-position masks and ten pairs). Half-scale logit differences.
Approx 0.496 dense matrix TFLOP per sweep including last logits,
twice with precision audit. No gradient steps or free generation.
See reproduction.md and hypothesis.md.
