# Does transfer improve free copying without worsening false copies?

Use the first eight seven-eighths offsets per phase 105 confirmation
book. Check separation from three-quarter and next grid windows.
Use the same valid and misleading cue construction as 96 but take
the changed first suffix token from offset 16 or the next distinct
token within the gap, bridge from offset 10. Use the seven-token
cue, three-token displayed suffix, three bridge tokens and repeated
cue. Generate three unrestricted greedy tokens using Instruct logits
plus half the base head 168 ablation response at prediction positions.
Use generated prefixes only. Compare complete true suffix hits against
both donors, probability mixture and base self amplification. Require
positive simultaneous lower bounds on balanced pairwise hit gains
and no increase in misleading distractor copies vs Instruct. Use
eight-book bootstrap, 20,000 draws seed 11501, Bonferroni 95% over
four gains. For controls use equivalent causal exact-match scoring
along both references. Verify transfer rollout against both indicators.
No training. Valid cues expose answers, misleading cues do not.

Pre-run amendment. Use the three tokens immediately preceding the
cue as bridge to avoid exposing future prose after the target.
Require separation from earlier windows including this bridge.
