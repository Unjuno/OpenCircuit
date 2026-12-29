# Phase 23 · Cross format and table identity

    bash scripts/check_research.sh && mkdir -p experiments/23

Use phase 22 calibration unchanged. Generate new tables with fresh seeds.
For every underlying table cross colon vs equals and comma vs newline
separators. Keep token IDs for keys and values fixed within table.
Preregister a static control, a fixed separator-only rule (corrected mean
for comma, corrected 31m for newline), and a calibration-learned router
using only unlabelled prompt states at inference. Hold out entire tables.
Evaluate both queries jointly. Compare a matched corrected single-donor
selector and estimate donor by format interaction with table-clustered
intervals. Record costs, abstentions and harm. Complete the experiment
after independent recount and PR publication, then update the next
falsification without closing the standing research objective.
