70M and pair solved 16/64, all step one. Scaling 70M destroyed
six hits. No path solved another increment. The three-token
output budget covers two terms, yet shorter tokenization did
not ensure success. Model size, training corpus and segmentation
vary together. This design cannot isolate any of those effects.
Rule 64/64. Gain and harm columns compare scaled to original.

114,989,056 resident parameters, no updates. Seven shared prefix
positions per donor then 12/18/18 decode positions including
readout for 14/31/70M. About 0.177 dense TFLOP across 64 items
excluding attention products and softmax.
