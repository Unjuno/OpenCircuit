# Separate rescue and harm under a format shift

[Decision rule](hypothesis.md) · [Replay](reproduction.md)

Reuse phase 39 offline inference, fingerprints and feature checks.
The 640 development queries come from phase 37. Test queries are
1,024 colon/comma then the same 1,024 with equals/newline. The two
formats are dependent. Within each format, exact match requires both
queries with both answer tokens. Each transfer predictor receives
first-step confidence and top-two margin from each of five paths.
The sixth (control) path is computed for compatibility and never used
by either policy. Both need the full downstream response before routing.

The old gate fits success probabilities. The new gate fits two separate
binary events per alternative, with unchanged scale statistics and
training rows. Neither event is conditioned on observing correctness
at inference. Their difference estimates net change. Separate fits
do not enforce a probability simplex. Choices include the two transfer
scores. The exclusive count excludes paired hits by either donor or mean.

Identical donor work to phase 39, about 1.159 TFLOPs including a
feature check. Zero updated donor parameters. Ten bootstrap fits
with 550 old and 660 new scalar coefficients. Estimate gradient work
as solver iterations times 4 × 512 × 10 FLOPs. This omits line search,
standardization and probability evaluation.
