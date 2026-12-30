# Five complete answers on unseen four-item lists
Each row contains 12 target IDs followed by five greedy 12-token
sequences. Columns follow results.csv from base to scaled Instruct.
choices.csv contains zero-based rule and learned selections.
The model sees only queries, and the post-generation policy sees
only inputs, model indices and outputs. Scores are unconstrained.
The oracle sees labels. Sets from phase 252 are excluded before
sampling. Both tasks are resampled as one unit per digit set.
