# Matched search budgets

[Design](hypothesis.md). Run `python run.py` from this directory on
the published audits. No network, inference, parameters or training.
Python 3.12 standard library. The first three audit columns are the
donors and mean. Take the union of four candidate hit sets, remove all
native and mean hits, then compare its size with each four-control
union after the same removal. A win means the proposal has more
exclusive items. avg_unmatched counts proposal-only items on average
over those subsets. Overlapping subsets are dependent. This analysis
cannot turn hindsight opportunities into measured routing gains.
