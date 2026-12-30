SmolLM2 generated 1695/1920 exact strings including 475/480 lookup
and 1220/1440 crossed. It missed 225, including 34 prefix misses.
Locked A pair could recover 23 (10.22% of errors) but replacing
SmolLM2 everywhere would lose 1380 correct answers. Even choosing
by labels adds only 1.08 balanced points [0.63,1.60] for A pair
or 1.32 [0.80,1.91] across all branches. The 48-hit screen failed.
These are opportunity bounds restricted to observed predictions.
Checkpoint size, digit tokenization and date familiarity all
confound donor comparisons. Test a harder format and internal
interventions before further whole-output routing.
