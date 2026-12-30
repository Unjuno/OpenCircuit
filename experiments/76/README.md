# Within-table order test

Follow [the protocol](hypothesis.md) and [reproduction steps](reproduction.md).
Rows in audit.csv follow table, order, delimiter format, then query.
Both orders use identical lexical items. The second moves the first
word of every value to the end. Paths, mask positions, greedy auditing,
parameter reuse and the 1.707 TFLOP dense estimate follow phase 73.
No parameters updated. Read environment.json for elapsed time and RSS.
