# Can a model detect when to abstain from amplification?

Use gaps 0–7 in phase 94 titles, with target starts at left+40,
bridge at target+50 and distractor from target+100. Enforce disjoint
positions before phase 95 midpoints. Follow phase 96 construction,
but score only original targets under valid and misleading cues.
Use intact SmolLM2 mean log probability of the three tokens shown
after the first seven as the sole decision signal. This signal
precedes the repeated query. Calibrate a single median on all
displayed suffix scores from the first four books without labels.
On eight remaining books apply head 168 half amplification only
above this threshold. No fitted weights, no threshold search.

Require positive simultaneous lower bounds on mean token log
probability vs always intact and always amplified, and on valid
minus misleading intervention rate. Resample eight test books
20,000 times seed 9701 with Bonferroni 95% over three contrasts.
Report exact suffix hits, decision counts and discrimination.
A balanced synthetic mixture does not estimate real cue prevalence.
