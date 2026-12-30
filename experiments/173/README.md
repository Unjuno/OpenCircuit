# Transfer audit
Repeat the phase 171 sweep on the 288 phase 172 examples, with
no refitting. Per-pair gain is additive minus joint mean token NLL.
The stronger comparison uses the minimum of four mean control losses.
Verify five per-item columns against 172. Approx 0.744 dense matrix
TFLOP, 84,494,336 frozen parameters, no decode or gradient steps.
See reproduction.md.
