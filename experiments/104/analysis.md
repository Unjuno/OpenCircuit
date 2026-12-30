# Transfer into Instruct did not improve prose continuation

Transfer reached four exact hits in 128, identical to Instruct,
with no new hits beyond both donors. Mean target log probability
changed by +0.00028 vs Instruct (adjusted interval −0.00028 to
+0.00089). It trailed base by 0.3143 and also lost to both output
ensembles. No contrast met its positive lower-bound criterion.
The selected head came from lookup, raw text may disfavor the
instruction model, and common ancestry may limit complementarity.
Only eight books and short contexts. Test the stronger recipient
with a separately selected prose head. No updates, 35.99 s,
2.496 matrix TFLOPs.
