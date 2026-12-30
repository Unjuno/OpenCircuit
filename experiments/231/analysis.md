The stored derivative 0.237053 agrees with the finite difference
0.237066. Both carry strata had positive derivatives, rejecting
sign cancellation. A scale of .99 reduced tens NLL to 1.5445 from
1.5468. Zeroing increased it to 1.6683. The unit step overshot.
Halving reduced NLL to 1.4820 and improved tens hits from 30 to
32 but full answers stayed at eight. These are training diagnostics.
Curvature, the mismatch between NLL and exact match, and remaining
units errors can coexist. The audit does not establish the cause
of each validation error. Test a two-position factorial next.
134,515,008 frozen parameters, no updates. About 1.41 dense TFLOP
for 96 prompts, 51 prefill positions and fourteen additional
positions plus fifteen output projections.
