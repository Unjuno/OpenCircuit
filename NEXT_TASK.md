# 251 · Intervene on the first generated list element

    python verify.py
    cd experiments
    mkdir -p 251
    cat 245/run.py 245/results.csv 250/analysis.md 235/run.py

Register a screen on 245 training triples only. Test whether a
small gradient-selected attention intervention at token two
reduces input copying while increasing complete nine-token EM.
Use Instruct, frozen top eight with small signed changes, opposite
and random controls, intact donors and the 245 probability mixture.
Report exclusive hits and losses plus syntax and digit preservation.
Require at least two net gains over every baseline and one
exclusive answer before confirmation. Use disjoint four-element
lists for length transfer. Do not reuse 248 for tuning or testing.
