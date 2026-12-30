# Full projection replacement
Each generated row stores three IDs for gold, host, selected,
opposite and random in order. NLL rows contain three forced
token losses per non-gold path. Host prefix is unchanged and
the last prompt position is the first modified input. Forward
hooks recompute projections using complete donor slices.
Controls in 302 are reused. The 95% interval resamples all
six views of each of 19 start positions jointly. It describes
this finite grid, whose targets also recur across start groups.
