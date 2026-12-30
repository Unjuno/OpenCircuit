# Date-level replication
Four contexts per date, causal scoring of three answer positions.
EM uses all three argmax hits. Interventions modify only token
three and earlier predictions must match intact. Use 70M prefixes
for signed transfer and 14M prefixes for self ablations. Frozen
84494336 slots, four 14M passes and one 70M per item, approximately
0.605 dense TFLOP. No training or free generation.
