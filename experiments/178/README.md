# Internal MLP substitution
See 177 for identical development prompts, metrics, baseline and
cache conventions. Plus evaluates the Instruct MLP directly on
normalized base states at all input positions and returns that
output to the base residual stream. Minus returns twice the base
response minus the proposed response. Masked zeros the base MLP.
Both real responses are computed for plus and minus. No training,
no free decoding. Full evaluation uses 17 passes and 10 extra MLP
calls per example. Approximately 6.884 dense TFLOP using the phase
177 convention. Two frozen checkpoints, 269030016 parameter slots.
