# Fixed head on arithmetic
Each answers.csv row contains three reference IDs, the generated
space and tens token, then alternative final predictions for intact,
double, zero and random. The reference answer is never injected.
The control is head 8 of layer 18 (zero-based) from phase 219.
The treatment is head 0 of layer 23. Bootstrap sampling preserves
the 160/160 stratum split and the paired actions. Inputs share
demonstrations so uncertainty is conditional on these examples.
