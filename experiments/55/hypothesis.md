# Validate a choice between fixed actions and trained gates

Use 512 fresh matched tables (5501). Reuse the two phase 51 fits.
For each observed format select the candidate maximizing paired hits
on phase 51's phase 48 validation split. Candidates in tie priority
order are 14m, 31m, mean, weighted, transfer, colon-trained gate,
mixed-trained gate. All learned gates use zero margin. Only the two
known formats are supported. This uses explicit punctuation and is a
control for the value of fine-grained conditional routing.

Require positive adjusted lower bounds on pooled paired gains relative
to both donors, mean, constant transfer, validation format rule over
five fixed actions, and mixed gate. Bonferroni 95% over six contrasts,
20,000 resamples by underlying table, seed 5501. Report a separate
hardcoded colon-trained gate on colon and unconditional transfer on
equals as an exploratory comparator. Do not change the selected paths
after seeing outcomes. No extrapolation to new templates.
