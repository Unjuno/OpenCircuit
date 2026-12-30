# Frozen response transfer to prose

Use phase 93 software and local SmolLM2 base. Fetch the US public
domain English texts from Project Gutenberg into /tmp/books94.
Run the following from this directory.

    mkdir -p /tmp/books94
    for i in 55 103 105 107 113 209 236 244 408 521 1155 10007
    do
      curl -fsSL "https://www.gutenberg.org/cache/epub/$i/pg$i.txt" -o "/tmp/books94/$i.txt"
    done
    python -m unittest
    python run.py
    python evaluate.py --save

File checksums in sources.json pin the downloaded editions. Updated
editions may require archived copies. Raw texts stay outside Git.
Recount with python evaluate.py. Repeat one writer to resume.
Audit rows follow config book order and then increasing position.
Each path gives three natural log probabilities and one exact hit.
Interval keys 0 and 1 compare self to base at multipliers 1 and
1.5. Keys 4 and 5 compare against adjacent head amplification.
Three model calls per query at length 22 and three vocabulary
projections each cost about 2.808 TFLOPs. No training. Same donor
parameters reused. Pretraining overlap cannot be excluded.
