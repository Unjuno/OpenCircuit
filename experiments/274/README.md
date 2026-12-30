# Layer-matched randomization
Each generated.csv row stores three unrestricted greedy IDs per
arm in results.csv order. The selected heads use scale 1.5.
Uniform adds 1/48 to every multiplier. Matched draws sample
two of eight indices per model without replacement inside the
selected layer. Seeds and global head indices are in results.csv.
Ties count equal correctness. Intervals summarize selected minus
control as fractions of tables, without multiplicity correction.
