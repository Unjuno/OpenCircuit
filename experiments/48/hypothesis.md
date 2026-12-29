# Do explicit rescue and harm predictors generalize to a new format?

Use phase 37 fit and validation and 512 unseen tables from seed 4801.
Render each in both the training colon/comma format and equals/newline.
No new vocabulary. Use the same ten first-step features and action menu
as phase 39 full. Estimate the probability of a rescue and of damage
relative to 14m separately for each nondefault action (31m, mean, head
13 response). Logistic C=0.1 with the same ten whole-table bootstrap
samples. Choose largest average rescue minus damage above the original
margin grid tuned for validation paired hits, ties favor abstention.
Compare to the locked phase 39 full policy and both donors and mean.
Require positive lower bounds vs all four on equals/newline and no
point drop vs the prior policy on colon/comma. Bonferroni 95% over
four paired percentile intervals with 20,000 table draws. Report
descriptive format changes using matched tables. Do not pool formats.
Record the two transfer-event Brier scores and AP. No test tuning.
