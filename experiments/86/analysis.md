# Amplification depends on decoding

Self solved 192/512 ranked pairs vs 151 for 14m, 103 for 31m and
153 for mean. Against 14m it gained 45 and lost four. Unrestricted
greedy self solved seven vs two, one and four respectively. All
three greedy adjusted lower bounds were zero. The generalization
criterion failed. The self advantage over 14m increased by 36/512
under ranking (simultaneous interval +2.93 to +11.33 points).

The candidate prior removes invalid outputs and supplies value
boundaries. Floor effects can shrink absolute greedy differences.
The first-token copy control reached 226 with self, including 179
modifier-last and only 47 modifier-first. Suffix likelihood may
introduce lexical bias. Test this interaction on fresh tables.
The control hard-codes copying. No evidence for free-generation
superiority. No fitting, 1.450 TFLOPs, 213.6 s shared CPU.
