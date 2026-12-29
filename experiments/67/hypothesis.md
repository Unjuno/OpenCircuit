# Does the partition forecast add information beyond response norms?

Repeat phase 65 on the first 256 phase 58 windows each from two new
titles, Leviathan and Les Misérables. Freeze the three held-out pairs.
Compare absolute partition shift with the product of root mean square
singleton logit shifts, centered across vocabulary, and the product of
their standard deviations weighted by anchor softmax probabilities.
These approximations ignore the angle between response vectors. Also
report absolute anchor-weighted covariance as a Taylor control.

Primary measure is the difference in Spearman correlation with actual
absolute interaction. Average six within-pair and within-title
correlations equally. Resample 16 contiguous blocks of 16 prompts
within title, sharing indices across pairs and predictors. Recompute
midranks in every resample. Require positive adjusted lower bounds vs
both norm products, 5,000 draws with seed 6701 and Bonferroni 95%
over two contrasts. No selection on target tokens or joint outputs.
The joint pass evaluates the forecast. No new training.
