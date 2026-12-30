# Phase 94 · Test head specificity outside repeated lookup templates

    python verify.py
    cat experiments/93/{hypothesis.md,analysis.md}
    cat experiments/69/{README.md,hypothesis.md}
    ls /tmp/SmolLM2-135M
    git status -sb

Check all earlier text manifests. Select unused public-domain prose
with verifiable provenance and no excerpt overlap. Keep text outside
Git. Before scoring, register a continuation likelihood test for
SmolLM2 head 168 vs base and head 169 at equal multipliers 1 and
1.5. Use phase 93 causal scoring, fixed-length contexts, multiple
books, nonoverlapping chunks and book-level uncertainty. If fresh
books are unavailable, register an independent synthetic domain
shift and document the limitation. Preserve zero-gradient checks,
cache and counts. Report both likelihood and complete suffix hits.
Update PR 1 and continue. Do not tune on phase 93 or retire the goal.
