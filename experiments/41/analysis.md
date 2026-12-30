# Prospective evidence within one lookup distribution

Full routing solved 340/1024 against 278 for 14m and 213 for mean.
Its net gain over 14m was 78 rescues minus 16 losses, +6.05 percentage
points (simultaneous interval +3.61 to +8.59). All seven comparisons
passed, including feature_only at 316 (+0.39 to +4.39 points).
That comparison still changes both the action and the margin. The
matched control achieved 303 without choosing the alternate effect.

Of 48 exclusive pairs, 19 needed the action under the finite oracle,
16 survived per-query interpolation and 13 survived even per-token
interpolation (4 and 9 by chunk). This satisfies the prospective test.
These 13 establish a limitation of convex logit combinations on
individual examples. They do not establish superiority over a global
oracle or demonstrate a self-contained transplant. Score scaling,
shared token statistics and reliance on this specific model pair
remain alternatives. Phase 42 changes vocabulary and matches margins.

The extra 38 oracle queries add about 11.0 GFLOPs to phase 39 costs.
The ten bootstrap fits use the same development examples as phase 39.
