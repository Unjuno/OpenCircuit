# Are fitted weights evidence of useful response effects?
Five exact copies of 70M split mass without changing predictions.
For each of MLP and head blends, replace five responses by 70M at
fixed fitted weights. Also refit an eight-component duplicate
control from uniform initialization with 200 EM steps on 150.
Require each real blend to beat both controls at 32 tokens in
NLL with adjusted paired intervals. Bonferroni over four contrasts,
20000 book draws seed 15701. Secondary diagnostic on 155/156.
Report shorter context descriptively. No tuning.
