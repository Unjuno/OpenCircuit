# Dataset structure and overlap audit
Check all four continuation panels (293, 295, 297, 299) for
unordered set collisions, repeated bigram ambiguity, exact
target reuse across panels and sequence overlap. Use a fixed
algorithmic control that locates the last two prompt tokens
as a unique earlier adjacent pair and copies four following
tokens, abstaining if the match is ambiguous or too short.
Any error falsifies deterministic solvability by this rule.
This is task knowledge, not a learned or routed solution.
Check the 299 token vocabulary is disjoint from training.
No model selection or change to the primary tests.
