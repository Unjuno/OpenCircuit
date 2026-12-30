# Branch confidence before units
Replay the same 239 training grid. Run the entire tens decision
twice with the two head schedules. Use joint only when its top
tens digit token differs and has higher log probability than
the intact top token. Compare never, always, inverse choice and
random assignment matched on disagreement count. Reuse stored
units for evaluation. Require more hits than each deterministic
control, positive lift over expected random allocation and a
positive lower two-way 95% bound vs never (20000 draws seed
24101). Diagnostic only. No tuning. Separate any unit-only
effects when the top tens tokens agree.
