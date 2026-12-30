# Month head sweep
Screen only event_train with the frozen 211 greedy prefix. Compare
each of 24 heads at −1, 0, 2 with intact, phase 211 suppression and
a random zeroed head (default_rng 21501). Select by crossed hits,
then lookup, then layer, head and scale in ascending order. Require
at least one crossed hit missed by intact and suppression before
a fresh test. Report losses too. Check exact branch replay and
separately check SmolLM2 prompt tokenization and greedy prefix.

SmolLM2 feasibility uses the first 32 train tables and greedy six-token EM plus four-token prefix EM. No model selection.
