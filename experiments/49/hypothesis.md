# Can selective reverse transfer preserve correct answers?

Fresh seed 4901. Disjoint sequential table splits 128 fit, 64 validation,
256 final. Keep the phase 47 response unchanged. Two actions only,
base and transfer. See log top probability and top-two margin on the
first token of both actions. Standardize on fit queries. Estimate query
success using two logistic heads with C=0.1, averaging ten whole-table
bootstrap fits. Transfer when predicted advantage exceeds a validation
cutoff from 0, .01, .03, .10, 1. Maximize paired validation hits, then
abstentions, then cutoff. No second-token information. Record unconditional
transfer too. Require positive simultaneous EM gain over base, Instruct,
mean and unconditional transfer on 20,000 paired table draws (Bonferroni
95% family), and fewer lost base hits than unconditional transfer.
Report NLL as secondary. A null result is plausible at this sample size.
The adjacent head was controlled in phase 47 and is omitted to save one
pass. No claim about generalization across unrelated models.
