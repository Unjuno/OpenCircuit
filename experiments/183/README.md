# Pythia to SmolLM2 through shared ByteLevel tokens
Receiver probabilities use the SmolLM2 vocabulary. Match ByteLevel
vocabulary strings exactly excluding added and special entries. On
each observed prefix re-encode for Pythia and abstain if text fails
roundtrip, contains a replacement character or the receiver encoding
changes. Right padding is causal. Mask the last observed position
only. Projected probabilities copy shared donor mass and allocate the
remainder proportionally to the receiver distribution. The response
adds half the intact minus ablated donor log probability to each
matched receiver logit before normalization. Unmatched logits stay
unchanged. Reversal negates this effect. No trained connector.

One receiver pass with three projections and three donor passes on
each of three prefixes. The last column records padded donor length.
Dense cost includes padded projections at two FLOP per MAC, excludes
attention products, masking and tokenization. 148582720 frozen slots.
No free generation. Three reference argmax hits imply greedy EM.
