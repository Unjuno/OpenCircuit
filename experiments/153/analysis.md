# Label-aware headroom coexists with negative average transfer
Adding five alternatives reduced oracle NLL by 0.137 nats/token
with one path per sequence and 0.316 with per-token choices.
The actual gate was 0.999 above the expanded token oracle. Every
single transfer increased average loss vs 70M. Enlarging a set
can only help a minimum, and noisy paths can occasionally improve
by chance. This does not show identifiable conditions or better
greedy decoding. Test a fixed learned probability blend on fresh
works before adding a more costly token router.
