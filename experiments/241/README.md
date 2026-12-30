# Tens confidence
screen.csv stores a generated space ID and then the intact and
joint tens token IDs with their respective top log probabilities.
The gate sees no answer or units logits. The generator does both
full tens passes. Outcome replay reuses the corresponding 239
units branch and asserts exact agreement of the first two tokens.
Random hits is the analytical expectation for uniform selection
of the same number of disagreement rows.
