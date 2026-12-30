# Repeated prefix attention as an automatic descriptor
Use 128 novel four-record tables. Each query asks for one of
four three-word continuations, one query per table, balanced
by slot. SmolLM2 base and Instruct, phase 27 checkpoints. Score each
head by attention from the final prompt position to the token
after an earlier matching two-token suffix minus mean attention
to the other three value starts. Prompt only, no labels.
Freeze two highest mean heads per donor for a separate screen
if each donor has at least one positive mean above .05 and
the leading head is in the top two of both 64-table halves.
Report by slot and early/late split. This describes attention
and cannot demonstrate a causal benefit.
