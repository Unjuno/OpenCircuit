# Follow-up protocol

Alice is retired. On Frankenstein (84, skip 104 lines), use the same
training, calibration and validation rows. Pool four paths (mean, MLP,
attention, joint) and fit logistic correctness from path identity,
first and second token agreement with all paths and native confidence.
Select maximum predicted correctness with validation margin from the
same grid (tie favors abstention). Full decoding required. Same primary
criterion as Alice. Compare simple sequence voting and fixed attention.
