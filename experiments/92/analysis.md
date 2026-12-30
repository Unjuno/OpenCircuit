# A stronger scale-only likelihood control

Self improved mean full-vocabulary target log probability by 0.203
nats/token vs base (adjusted interval 0.188 to 0.217), but lost
0.507 vs scaled base (−0.555 to −0.458). The joint test failed.
Perplexities were 10.68 base, 8.72 self and 5.25 scaled. Paired
hits were eight, ten and eight of 256. Scaling preserves argmax.
The likelihood endpoint is sensitive to calibration on repetitive
prompts. The candidate prior, predictable suffixes and the selected
scale can all affect comparisons. Test amplification at equal scales
on fresh tables. 4.992 TFLOPs, 88.3 seconds and zero training.
