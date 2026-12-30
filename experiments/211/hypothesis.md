# Predict rescue and harm from branch responses
After 209 generate 480 training, 160 calibration and 160 validation
tables. All splits exclude tables used in 199 through 209. Retain
206 prompt scores. Compare logistic rescue and harm models using
(A) prompt scores only, (B) scores plus confidence and disagreement
features from the two greedy branches, (C) branch features only.
No task labels enter the classifiers at inference. Both branches
must execute for B and C. Fit independent rescue and harm logits
using L2 C=0.1, standardized features and equal task weighting.
Choose thresholds on rescue minus harm probability by calibration
balanced EM over −0.30 to 0.30 in steps of 0.01. Ties prefer
fewer interventions. Validation chooses by balanced EM, then lookup
hits then order never, local, donor, A, C, B. Advance a learned
event policy only if it beats both prompt triggers in balanced EM
and loses no more than five lookup points vs intact. Keep a parser
as external reference. Report within-task rescue and harm AUC.
