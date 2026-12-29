# A third frozen recipient

[Protocol](hypothesis.md) · [Replay](reproduction.md)

The first 128 phase 33 style noun tables from a fresh seed are used
after abstract overlap checks. Order within a table is colon/comma,
equals/newline, colon/newline, equals/comma. Two rows per rendering,
first then last query, each requiring both output tokens. The bootstrap
keeps all eight query rows of a table together. Vocabularies and all
token round trips must match across checkpoints. The target score is
greedy exact match. NLL uses the teacher-forced prefix.

Self, to31 and to70 add half the logit response of Pythia 14m head 13
to each intact model in turn. Mean3 is the arithmetic average of all
three logits. Mean2 uses 14m and 31m only. The expanded oracle may
choose to70 or any reference independently per query after seeing
correctness. No labels influence the fixed policies. More oracle hits
do not establish a working selector.

No training. Shared sweep of 1,024 queries with two 14m passes, one
31m and one 70m pass, about 1.168 TFLOPs of dense projections. A
deployed to70 path does not use 31m. The same 14m state is read
twice. It counts once toward unique stored parameters.
