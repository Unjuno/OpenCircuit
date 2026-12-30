# Paired template changes
Cells 0 and 1 use the arrow. Cells 2 and 3 use maps to. Odd cells
replace the slash with a period. Each table and its four queries
are held fixed across cells. Each CSV has six reference tokens,
four greedy prefix tokens and two pairs of digits (intact, last
only). Only the final prediction is intervened on. Room is the
balanced exact-match improvement possible if every wrong last
token could be fixed without introducing errors. Reachable is its
raw count. Error histograms use intact greedy output. Lookup and
crossed each contribute half of balanced EM. Net is unweighted.
Gain intervals are descriptive. The four primary contrasts use
jointly sampled tables, retaining the within-table dependence.
