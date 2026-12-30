# Does suffix scoring reverse its effect across value orders?

Repeat phase 86 on fresh 128 matched tables with seeds 8901/8902.
Require three positive simultaneous lower bounds for self under
(1) full ranking minus first-word copying for modifier-first,
(2) copying minus ranking for modifier-last, and (3) a fixed rule
using the preferred method per order vs the identical rule on 14m.
Also require that rule beat 31m and mean logits under equal access.
Bootstrap matched tables 20,000 times seed 8901 with Bonferroni 95%
over five tests. Order is externally supplied to all methods. This
tests a diagnostic schema prior, not automatic routing. No fitting.
