# Does the locked score distinguish rescues from damage?

Retrospective diagnostic on three exposed Pythia books. No tuning or
new policy. Estimate the transfer-minus-14m predicted success gap with
the phase 37 ten bootstrap models. On raw donor misses measure rescue
ranking by this gap. On raw donor hits measure harm ranking by its
negative. These conditional strata require labels and are analysis only.
Report AUC, average precision, prevalence and the Brier score for
unconditional transfer correctness using the predicted probability.
Do not interpret the difference of probabilities as a probability.

For each book compare actual transfer usage to uniform query selection
of identical size in expectation. Count rescued and damaged queries for
the observed transfer choices vs 14m. Other choices revert to 14m here.
Require positive lower bounds for excess net correct queries over
uniform selection in all three books (Bonferroni 95% paired table
bootstrap, 20,000 draws). Recompute the selection rate per bootstrap.
Record missed opportunities. This tests targeting within the observed
data and cannot independently validate the score or paired success.
