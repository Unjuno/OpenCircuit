# Diagnose the failed gradient direction on training prompts
Use only the 96 training rows from 230. Replay the chosen tens
head at scales 0, .5, .99, 1, 1.01, 1.5 and 2. Check the central
difference of mean tens NLL against the stored gradient within
0.002 absolute tolerance. A mismatch blocks interpretation.
Call overshoot if gradient is positive, .99 reduces NLL but
zero increases it. Call cancellation if group derivatives have
opposite signs. Report greedy EM and NLL at every scale. No
selection or follow-up tuning based on the validation outcomes.
