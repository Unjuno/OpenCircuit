# The fitted mixture accounts for most of the improvement

Screening selected a 25/75 mix of 14m and 31m at temperature 1.
Head 11 with positive sign improved validation NLL from 4.81278 to
4.80997. All four validation options solved four queries. The chosen
path reached 38/1024 vs 37 for the fitted anchor, 34 for 31m and
33 for equal logits. The single added hit was in Ulysses. No anchor
hit was lost. The adjusted interval for the EM gain over the anchor
was [0,0.39] percentage points. The primary rule failed.

The policy reduced NLL relative to 31m and equal average, but relative
to the tuned mixture the interval spans −0.00160 to +0.00597 nats.
The adjacent head had worse NLL yet the same count as the anchor.
A small development set, selection among 48 signed candidates and
same-author overlap may inflate the screen effect. Keep the calibrated
mixture as a control. Next examine prediction of non-additive interactions.
