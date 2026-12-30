# Does the selection procedure transfer to addition?
Separate from 229, exclude all its operands as unordered pairs.
Sample 48 training and 64 validation problems per carry stratum.
Use the same four demonstrations. On training only, independently
differentiate tens and units cross entropy over 270 head multipliers.
Condition each gradient on correct preceding tokens. Choose one
position and head by largest absolute mean gradient over all
training rows (zero contribution for unreachable rows), ties by
earlier position then smaller index. Double for negative gradient,
zero for positive. Freeze before validation. Compare greedy EM
with intact, opposite direction, a seeded random head at that
position and the fixed 229 intervention. Require strictly higher
EM than all four and at least four net rescues vs intact for a
new confirmation. No substitution after review. Descriptive
stratified bootstrap seed 23002, 20000 draws.
