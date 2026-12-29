# Wait for a shared first token before considering the override

New seed 7401, 128 two-token tables in four formats. Use the frozen
phase 56 gate and to70. Generate the first token from each path without
reference conditioning. If the first tokens differ, retain the incumbent.
On agreement compare second-step top log probability conditioned on the
same generated token. Choose to70 only when strictly higher. Also test
top-two gap as a secondary descriptive control. No fit or threshold
search. Compare against incumbent, all three donors, three-way mean
and unconditional to70. Require strictly positive simultaneous lower
bounds on all six paired EM gains with Bonferroni 95%, 20,000 table
draws seed 7401. Require at least one net rescue over incumbent.
Report damage, query switches, and agreement-constrained two-action
oracle headroom. Treat labels only as evaluation data.
