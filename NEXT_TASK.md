# 164 · Change the response donor

    python verify.py
    cat experiments/156/{run.py,fit.py}
    cat experiments/163/analysis.md

Register 31M attention responses into 70M with 32-channel head
slices, eight heads per layer. Use one predeclared head per
corresponding layer without tuning on test. Fit the same 200-step
mixture on phase 150 reference prefixes. Compare on new .85
positions in 134 works after explicit boundary checks against 134,
158 and 162. Keep the 14M blend frozen, learned intact, simple
mixture and donor controls. Compare NLL and three-token EM with
book intervals. Record compute and donor checksums. No claims
of independent training corpora. Keep the research goal active.
