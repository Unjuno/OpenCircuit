# Calibrated overrides rarely fire

Validation selected 0.05 (43 pairs). On 768 test queries only three
switched, rescuing one and harming none. The gate reached 129/384
pairs vs self 128, 14m 123, 31m 56, mean 96 and margin 113.
The simultaneous lower bound vs self was zero. Only 31m and mean
were clearly exceeded. The five-way test failed.

Among 452 correlated disagreements there were 123 rescue events
and 269 harm events. Rescue AUC was 0.636 and harm AUC 0.670.
Weak discrimination, conservative thresholding and an objective
trained per query but selected per pair could explain abstention.
No tuning on these test inputs. Compare against a validation-only
abstention rule on independent inputs before increasing complexity.

22 fits, 404 coefficients and approximately 10.29 million gradient
operations. The 43.19 s inference record covers restart with 51/64
batches cached. Original elapsed time unavailable. No donor changes.
