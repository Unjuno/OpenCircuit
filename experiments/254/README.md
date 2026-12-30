# Greedy continuation after position-specific scaling
Use 251 selection at token two. Fit separate scale vectors for
tokens five and eight with intact teacher-forced prefixes.
Each gradient row covers 30 layers times nine heads in layer
order. The same random indices as 251 receive the corresponding
position's signed scales. CSV layout follows 251 with arm order
first only, add second, add third, add both, add random at both.
Replay checks prefix invariance and identity with 251 first-only.
