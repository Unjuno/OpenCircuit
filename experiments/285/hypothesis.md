# Combine within a trajectory
Reuse exploration only. Test four alternatives to choosing
complete responses. Use margin heads in 31M and attention
heads in 70M or the reverse, average the head multipliers
within both models, or scale all three unique heads by 3.
Preserve six total excess multiplier units per donor and
one decode per donor per token. Require at least three net
hits above best 283 static and two new hits beyond the two
original selection methods. Pick highest eligible EM in arm
order for new-length testing. Record gains, losses and slot.
