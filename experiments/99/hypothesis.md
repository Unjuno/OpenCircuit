# Can selective prefix removal recover original prose?

Use all 15 gaps of phase 94 in the eight phase 98 books. Start
at midpoint + 150, strictly past the phase 95/96 spans. Use phase
98's four distractors and choose the most plausible. Freeze the
phase 97 threshold. Above it retain intact full context, otherwise
drop ten prefix tokens. Score the intact model on the final ten
prompt tokens as the always-short control. No amplification or fit.

Require positive simultaneous lower bounds for balanced token log
probability gains vs full and short, and misleading-only gain vs
full. Resample eight books 20,000 times seed 9901, Bonferroni 95%
over three comparisons. Report exact rescues and losses by cue
and require at least one net misleading rescue for a recovery claim.
