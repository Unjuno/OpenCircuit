# Exact subset averages
Run python -m unittest, python run.py and python evaluate.py here
after 141. No new model calls or training. For each width enumerate
every subset once, retaining the original ordering for ties. Each
question gets the average hit probability across subsets. Resample
books jointly across widths. Width zero uses only 31M. For k > 0
the hypothetical cost is one intact pass per donor and k ablated
14M passes. Parameter slots count each donor once regardless of
repetition. No inference saving was measured.
