# Phase 27 · Same-base public model pair

Use HuggingFaceTB SmolLM2-135M and its Instruct derivative in raw
completion mode on 128 new seed-27 tables (four crossed formats).
Use 32 disjoint tables for input-independent control estimation.
Keep lowercase vocabulary from phase 23, encoded natively. For each
direction, replace half the final MLP update by its counterpart on
the identical prefix. Average altered and unchanged donor logits.
Compare to half attenuation, mean training update substitution and
a half contribution from an unrelated training prompt. Select direction
on 32 further validation tables by total paired hits (ties favor
Instruct receiver). Test 128 whole tables. Require paired positive
adjusted lower bounds against both donors, mean, matched attenuation,
constant and unrelated actions, and at least one exclusive hit.
Estimate actual opportunity and damage even if interventions are inert.
No claims about independently pretrained donors.
