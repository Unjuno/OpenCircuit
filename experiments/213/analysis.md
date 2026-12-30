A exceeded both donors and probability averaging on this reused
set. Gains in balanced EM were 2.15 points over 14M [1.04,3.16],
11.35 over 70M [7.85,14.97] and 5.83 over average [2.90,8.72].
Intervals control three comparisons within this exploratory phase.
A added 91 hits absent from all three baselines and lost 13 vs
14M. Only 22 more hits were possible by switching month branches.
The prefix row scores just two tokens. Both ceiling rows use labels.

This is compatible with a simple table rule, suppression of copying
in the host, or recalibration of local information. The 212 parser
scored 30.07%. Test refitted local-only control next. These tables
do not establish transfer to new tasks or independent model families.

84,494,336 frozen slots, zero updates. Two 70M executions and one
14M per query with cached 36-token prefill and two decode steps
cost approximately 6.35 dense TFLOP total (38 positions per model,
three output projections, omitting attention products and softmax).
14M standalone and A reuse phase 212. No repeated parameters counted
toward unique capacity.
