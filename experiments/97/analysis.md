# A visible-suffix gate improves mean likelihood on easy negatives

Four calibration books gave a median of −4.962790251. On eight other
books the gate selected 44/64 valid and 7/64 misleading cues (AUC
0.908). It gained 0.0185 nats/token vs base and 0.0340 vs self.
All three simultaneous intervals cleared zero. Exact hits were 47
vs 46 base and 48 self. All methods missed every misleading suffix.

The gate reduced average damage but did not restore exact recall.
Distractor syntax, lexical rarity and the balanced mixture may make
classification unusually easy. Test the frozen cutoff on plausible
distractors. Books were held out from calibration but previously used
in other analyses. No fitting, 2.273 TFLOPs, 29.70 s.
