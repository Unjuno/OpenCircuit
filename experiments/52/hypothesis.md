# Is a second donor necessary for the fixed head effect?

Use seed 5201, 512 fresh noun tables rendered twice as in phase 51.
Fix 14m flat head 13. Primary format is equals/newline because on
exposed phase 48 the fixed transfer was strong there. Compare adding
half the deletion response to 31m against adding the identical vector
to 14m itself, scaling the source head output internally by 1.5 before
the attention output projection, both intact donors and their mean.
Intervene on both prediction positions. Frozen weights and no selection.

Require positive lower bounds on all five paired EM differences in
equals/newline (Bonferroni 95% family, 20,000 whole-table draws with
seed 5201). Require at least one fixed transfer hit unavailable to any
per-query choice among these five. Also check a stronger descriptive
oracle allowing 14m, 31m and arbitrary convex logit mixing, either
self control, or a 25/75 weighted mixture. Use phase 40 tolerance and
tokenwise interpolation. Colon/comma is a prespecified descriptive
stress test, not an alternative primary endpoint. Record both formats,
per-token NLL, damage and rescues. No post hoc scale selection.
