# MM-DD to DD/MM
Four demonstrations, last query, then a leading space with a
two-digit field, slash, and two-digit field. Both frozen checkpoints
agree on the tokenization. No constrained decoding. Each 38-token
causal input yields the three target distributions given the
reference prefix. EM requires every argmax correct. Later field
scores after errors are teacher forced, not generated continuations.
The masked donor loses one attention head from the final query
position onward. Transfer half the intact minus masked donor logits
to 70M or reverse this sign. Predictions in train.csv are token IDs.
No training or free generation. Six 14M and one 70M calls per item,
84494336 frozen slots and about 0.283 dense TFLOP including three
vocabulary projections per pass, excluding attention products.
