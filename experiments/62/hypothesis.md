# Can single responses predict interaction before a joint deletion?

H3, new titles War and Peace and The Brothers Karamazov, 512 windows
each under phase 58 sampling. Use phase 61 validation-selected head
11 and the only other positive-sign finalist, head 0. Keep 25% 14m
and 75% 31m anchor and response scale 0.25. Both head indices are
on 14m. Compute logit effects of deleting each independently. At
the first prediction position estimate interaction by the log
partition of each singleton minus the log partitions of the anchor
and the sum-of-responses path. This equals log probability synergy
under additive response, without knowing the target. Compare with
actual target log probability interaction from a joint two-layer
deletion. Save the prediction before the joint pass. No fitting.

Require positive lower bounds on MSE reduction vs zero prediction
in each title, with Bonferroni 95% over two contrasts and 20,000
draws of 16 contiguous 32-window blocks per title (seed 6201).
Secondary only, report actual two-token greedy hits and teacher-forced
NLL for all paths including intact donors, mean, additive and joint.
This predictor already uses both singleton forwards. It cannot claim
pre-execution or cheap local prediction. Do not route on the target.
