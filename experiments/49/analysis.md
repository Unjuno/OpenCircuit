# The selector never abstained

Transfer solved 29/256 vs 22 for base, two for Instruct and eight for
mean. It gained ten and lost three vs base. The simultaneous interval
for the difference from base spans −0.78 to +6.25 points. All 512
queries selected transfer. The gain over unconditional transfer was
exactly zero, with no reduction in damage. The registered test failed.

Validation selected 0.03. Stored predicted gaps range from 0.030298
to 0.059034. Both fitted successes are overestimated on average
(0.337 and 0.381 vs 0.303 and 0.332 observed). Only 11 rescue and two
harm queries occurred during fit. Limited discordant data, shared
confidence features and a coarse cutoff grid can all contribute.
The two-action oracle solved just 32, three more than transfer. Adding
Instruct and mean raised this ceiling to 38. The raw two donors and
mean together had a ceiling of 30. These bounds use labels after
inference. They suggest testing menu expansion before a larger gate.
The fitted predictors cost about 720,896 gradient FLOPs in total.
