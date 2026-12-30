# Label-free candidate consistency
Training diagnostic. Select one complete output from SmolLM2
base, Instruct and mean. Prefer candidates preserving the input
digit multiset, then support count of identical complete outputs,
then mean, Instruct, base. This is a hand-engineered task constraint
and uses all branches. No operation-specific ordering or answers
enter selection. Compare majority with identical tie order and
inventory-only with the same tie order. Require at least three
net hits vs mixture and strict superiority to both donors before
testing on disjoint digit sets. Record opportunity among valid
candidates and failure due to wrong ordering.
