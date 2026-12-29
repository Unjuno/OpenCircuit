# Learn where to add a head-dependent response

[Decision rule](hypothesis.md) · [Replay](reproduction.md)

Two prediction positions per query, two queries per rendering. Each row
contains five exact match flags then first-step log probability and
top-two margin for each path. Actions 0–4 follow the audit header.
The self and transfer choices add the same half-strength response to
14m and 31m respectively. The intervention includes all downstream
effects. The score-based selector needs both donors and the masked
14m forward. Test labels are read only in the evaluation step of the
routing pipeline. The first batch checks feature invariance when
replacing the teacher-forced continuation.

Training occupies the first 512 rows, validation the next 256, then
2,048 test rows. Order within table is colon/comma, equals/newline,
then (test only) colon/newline and equals/comma, with first then last
query for each. Bootstrap fits and paired inference preserve tables.
No new donor updates. Three passes per query plus a 32-query check,
approximately 1.019 TFLOPs for dense projections. The 50 regression
heads fit 550 coefficients. Multiply solver iterations by 4 × 512 × 10
for approximate gradient FLOPs.
