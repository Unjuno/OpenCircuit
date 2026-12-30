# Delimiter shift
Records now use space-equals and semicolon. Tables contain 26
prompt and three target IDs. Generated IDs follow results.csv
arm order in blocks of three. Scaled arms use the 275 pairs,
attention uses 268, matched uses the best 274 exploration draw
and uniform spreads the same gain across every head. Each
combination averages probabilities on its own generated prefix.
Report unadjusted paired 95% bootstrap intervals and compare
one-sided exact p values with .05/8. The 32 tables in each of
ten seeds are balanced across slots.
