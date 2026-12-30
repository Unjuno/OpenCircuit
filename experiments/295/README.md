# Prompt-only switching
Use intact final prompt states to select the scaled 14M donor
or scaled 31M/70M pair before any candidate token is scored.
The fit uses phase 293 labels, 294 normalization and ridge.
The two score columns are estimated rescue and harm. Ties keep
the pair. cross.csv records the normalized cross Gram matrix
between test and training prompts. It is only for offline
verification. Inference can use two linear heads on concatenated
states. The fit and selected execution are separate from the
ten counterfactual arms, whose ordering follows 293.
Re-evaluation checks exact ID equality with the chosen action.
Each ID row has 12 prompt and 4 gold tokens. Scoring reports
paired wins for the router vs each row, with unadjusted 95%
intervals. Apply the registered .05/11 threshold to exact tails.
