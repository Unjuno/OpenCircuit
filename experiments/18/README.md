# Step attribution

[Protocol](hypothesis.md). Run `python run.py` in this directory with
NumPy 2.3.5. With phase 17 features present, recompute agreement.csv.
Without them, use the published four agreement bits per item in phase 17
branch order. Each indicates the same first greedy prediction as mean.
A rescue with an unchanged first token requires a second-step correction.
If any correct branch differs on step one, all correct branches must
differ there. Assertions enforce this and the agreement of two correct
paths. Harm counts need not be disjoint across paths. No training, model
execution or new test data. The analysis uses observed labels for diagnosis.
