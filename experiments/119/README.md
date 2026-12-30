# Donor switching with and without the head response

Use the two local phase 27 models. Title and author header strings
were checked against earlier local books. Download the public domain
Project Gutenberg editions locally. SHA-256 hashes pin the files.
Prior training exposure cannot be excluded.

    mkdir -p /tmp/books117
    for i in 33 95 154 175 202 205 223 271 285 287 325 394
    do
      curl -fsSL "https://www.gutenberg.org/cache/epub/$i/pg$i.txt" -o "/tmp/books117/$i.txt"
    done
    python -m unittest
    python run.py
    python evaluate.py --save

Run here. Restart one inference writer to resume. Recount via python
evaluate.py. Use phase 116 column definitions. Each triple is valid,
first misleading, selected misleading. Selection uses visible suffix
scores only. First and selected can coincide. Primary counts exclude
the first misleading row. False copies are exact displayed triples.
The gate actually generates 324 tokens over 108 prompts. Verify both
true and displayed matches against separate causal prefix scoring.
180 length-nine scoring calls plus the phase 115 rollout and audit
budget over 108 prompts cost 8.009 matrix TFLOPs. No updates.
