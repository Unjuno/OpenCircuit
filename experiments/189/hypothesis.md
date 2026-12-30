# Leave-one-book-out gain concentration
Use only 184 training scores. Refit each pool excluding one book.
Define gain as positive log probability minus control log probability.
Call gains concentrated if each book's single largest gain, combined,
accounts for at least 25% of total positive gains against intact.
Report mean after dropping each maximum, and after dropping each
minimum as a symmetry check. Require positive full and trimmed means
against both intact and reverse to continue scaling. Describe positions
and base target surprisal bins [0,2), [2,5), [5,infinity). No routing.
