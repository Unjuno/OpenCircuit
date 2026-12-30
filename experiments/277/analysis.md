Scaled probability mean scored 164/320 vs 82 intact mean,
139 scaled 31M, 133 attention and 143 best exploration draw.
All eight comparisons passed (largest p .002033). All ten seeds
improved over intact mean. The 82 rescues without losses yield
a paired 95% interval of +20.94 to +30.31 points. 58 hits were
absent from all three intact arms. Only 11/80 first-slot queries
were correct. Shared vocabulary, prompt position and joint
probability smoothing may limit transfer. No hidden-state fusion.
No fits. 100,921,344 frozen slots. Two donors each reuse
25 prefix positions plus 21 decode positions and readouts per
query, about 1.21 dense TFLOP for 320 prompts under 268 accounting.
