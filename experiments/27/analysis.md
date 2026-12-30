# Direct exchange did not beat mean logits

Validation selected the base receiver with 8/128 paired hits vs 4
for the reverse swap. On 512 held-out format-table pairs, base and
Instruct alone scored 26 and 21, while mean reached 38. The selected
swap achieved 35 (one rescue, four losses), a difference of −0.59
percentage points vs mean with simultaneous interval [−2.15, 0.59].
One rescue was unique beyond both donors, mean and six controls.
Even a label-aware choice between both swaps and mean reached only 41.

Raw completion may disadvantage instruction tuning. Calibration was
sparse and the first query was much harder than the last (mean 71
vs 228). Shared ancestry may leave little complementary final-MLP
signal. Check native task competence and position sensitivity before
paying for deeper composition. Pythia tests used different tables and
a different architecture, so this is not a controlled size comparison.

The logged 866.51 seconds include deliberate scheduling pauses for
other CPU experiments and are not inference latency. Peak RSS was
1,714,740 KiB. Both full-model fingerprints matched after execution.
