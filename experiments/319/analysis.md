Selected 28 beat all ten disjoint draws, mean 23, median 22.5,
sample SD 1.49 and range 21–25. Four selected rescues absent
from these ten controls were still covered by intact or mean.
Conditioning on selected layers, control overlap across seeds
and in-sample head ranking prevent a generalization claim.
The original 318 random draw shared heads and scored 27.

1200 padded prefix plus 2400 decode positions, approx 0.90
dense TFLOP using 306 conventions. No optimization. One frozen
Instruct executed with both models resident. First launch
loaded the models and prefilled before an import collision
with 317 stopped it (extra 1200 prefix positions, about 0.25
TFLOP, timing unavailable). Fixed import order before scoring.
