# Amplification beats donors but superiority over the gate is unresolved

Fixed self solved 355/1,024 vs 290 for 14m, 172 for 31m, 273 for
mean logits, 284 for scale-only, 268 for the neighbor and 327 for
the frozen selector. Self gained 87 and lost 22 vs 14m and gained
144 and lost 62 vs mean. Adjusted intervals were +3.61 to +9.18
and +3.71 to +12.30 points respectively. All except the gate had
positive lower bounds. Against the gate, 85 gains and 57 losses
gave −0.59 to +5.96 points. The six-way criterion failed.

This weakens explanations based only on scale or arbitrary nearby
head amplification. One neighbor cannot represent all heads. The
two endpoints omit the middle key, a closed candidate set avoids
free generation errors and the gate was trained for a different
objective. Check all-key rotations and an independent family before
generalizing. No training. 3.465 TFLOPs of matrix products, 507.5 s
elapsed on a shared CPU. The response includes downstream computation.
