# Development-only book sensitivity
Remove each book in turn from 184. Compare positive pool weights
against 186 and predict the excluded book without its labels.
Flag instability if maximum total variation exceeds 0.25 or the
largest component changes in at least four folds. Compare held-out
NLL to base and 200-step positive. Require both mean improvements
and wins on at least 12 of 16 books versus both for exploratory
support. Overlapping training folds preclude independent-test
inference. No 185 or 187 data enter fitting.
