# Is ranking useful within each task?
Secondary diagnosis of 209. Split positive interventions into
rescues, harms and unchanged. Partition regret vs the intact/mask
label oracle by task. Compare intact, 70M trigger, 14M trigger
and prompt parser. Assess discrimination conditional on crossed
queries (rescue vs other) and lookup (harm vs other). Also decompose
the benefit over intact into task allocation and targeting within
each task at fixed observed take rate. Require positive lower bounds
for both ROC AUC minus 0.5 and within-task balanced benefit for the
70M trigger, Bonferroni three, 20000 table draws seed 21001.
No fitting, threshold search or new generalization claim.
