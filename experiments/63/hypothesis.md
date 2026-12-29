# Is magnitude predictable when sign fails?

Retrospective diagnostic using phase 62. Use absolute predicted
interaction as the only inference feature. Target absolute observed
interaction. Fit intercept and slope by ordinary least squares on
War and Peace and evaluate once on The Brothers Karamazov. Clip
predicted magnitude at zero. Compare with the training mean and report
rank correlation and median absolute error. Require positive lower
bound on MSE improvement and positive Spearman correlation. Paired
bootstrap of 16 consecutive 32-window blocks, 20,000 draws, seed
6301. Descriptive only because phase 62 outcomes informed the question.
Do not use target log probabilities as features. No gate is deployed.
