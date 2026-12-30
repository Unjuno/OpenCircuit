# Phase 29 · Score centering on exposed tokens

[Protocol](hypothesis.md). Fit the original phase 23 heads on the same
192 training tables and recover their predictions. Confirm the original
hybrid choices agree with the phase 25/26 releases. Use 64 phase 23
validation tables as the reference score distribution. Estimate changes
in mean predicted correctness on the first 64 tables per target set,
without using their hit labels. Subtract each shift from the corresponding
action score before applying the unchanged 0.05 override policy. Global
uses four offsets. Local uses 32 offsets, one per action, format and
query position. Corrected scores are ranking utilities, not probabilities.
This assumes query position is available from the prompt. Hold out the
other 192 tables within each set for this diagnostic. Both sets have
previously been examined.

From experiments/29 run `OPENBLAS_NUM_THREADS=1 python run.py` after
reproducing phases 23, 25 and 26 with their local states.npz arrays.
No donor passes beyond those cached. Head reconstruction repeats
approximately 3.06 GFLOPs. No added gradient training. No new labels.
