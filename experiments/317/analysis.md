The global directional check gave 10.64086 vs 10.63838.
Three heads overlapped between the top eight positive error
derivatives and eight most negative correct-repeat derivatives.
The selected set uses a penalty for any correct-repeat change.
Four of eight selected heads have negative correct-repeat means.
The layer matched draw shares three selected heads. Small group
sizes, saturation of the correct logit and token segmentation
can all affect ranks. Local derivatives do not establish full EM.
The pass flag qualifies the lock for a finite intervention only.

Rows in gradient.csv are 314 order, group 1 for wrong repeats
with correct past, 2 for correct repeats and 0 otherwise. The
remaining columns index 9*layer+head, zero based. Replay uses
float32 reductions to reproduce the original ranking and minimum.
All 40 unmodified argmax tokens matched the archive.

No parameter updates. 270 distinct gate coordinates per case,
10800 scalar derivatives in one backward. Two frozen checkpoints
resident, only Instruct executes. 1200 padded prefix positions
and 120 readouts including finite differences. With one additional
input-gradient pass through 40 positions, approximately 0.30
dense TFLOP (306 conventions). No optimizer. Wall time and
peak RSS in environment.json.
