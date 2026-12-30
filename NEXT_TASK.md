# 177 · Screen action diversity on SmolLM2

    python verify.py
    cat experiments/176/analysis.md
    cat experiments/105/README.md
    cat /tmp/SmolLM2-135M/config.json

Register a development-only action ceiling on phase 150 books
retokenized for SmolLM2 base and instruct. Contrast intact, probability
mean and residual effects of masked MLPs sampled across depth. Require
novel three-token full hits over intact paths even with an oracle
before fitting EM gates. Report NLL separately. Verify tokenizer and
weight hashes and avoid test positions until selection is frozen.
Base and instruct share ancestry. Keep independent donor replication
open. Continue past PR updates.
