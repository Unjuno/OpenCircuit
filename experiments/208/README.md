# Key permutation audit
Use the 70M slice and generator from 207. Seed −1 denotes the
unaltered pairing. Permute output channels of K and their biases
together before rotary transformations. Q stays fixed. Apply the
same permutation to every query. Fit nine logistic coefficients
per condition on 960 training examples and calibrate on 320 other
rows. Reuse the 1280 free-generation branches from 207. Scores
are calibration followed by evaluation. The bootstrap conditions
on the ten fixed seeds. No new decoding or donor updates. About
0.133 dense TFLOP for 11 × 2560 prompt QK projections, excluding
attention products and normalization. Each logistic loss and
gradient uses roughly 4 × 960 × 8 matrix FLOP. See models.json
for iteration counts.
