# Signed probability pools
Use the 183 bridge. One base pass over nine input tokens with
three final projections. Six donor passes per prefix (intact and
five masked). See summary.json for estimated dense TFLOP including
padding and excluding attention products and normalization. Frozen
148582720 slots. No free generation. Learn 2, 7 and 7 mixture
weights via expectation maximization on 576 reference tokens.
Approximately 7.4 million elementary operations for 200 iterations
over the three pools (four per token and component per iteration).
See 186 for a numerical audit. No new data for fit selection.
