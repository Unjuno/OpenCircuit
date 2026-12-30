# Selecting heads at the first output digit
See hypothesis.md for the training gate. Train CSV contains nine
gold IDs and greedy token one. Screen appends eight more generated
IDs per arm in lock order. Only the train gradient reads target
digit labels. The downstream cache reflects the scaled attention.
Replay compares every intact ID with phase 245.
