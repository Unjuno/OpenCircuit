# Functionally selected Instruct transfer

Use phase 27 local SmolLM2 donors. Download US public domain English
works from Project Gutenberg into a local directory. sources.json
pins file hashes. Run from this directory.

    mkdir -p /tmp/books105
    for i in 45 60 73 78 82 86 110 121 125 155 172 289
    do
      curl -fsSL "https://www.gutenberg.org/cache/epub/$i/pg$i.txt" -o "/tmp/books105/$i.txt"
    done
    python -m unittest
    python run.py --screen
    python run.py
    python evaluate.py --save

Restart one writer per stage to resume. Recount with python evaluate.py.
Screen columns are intact followed by the configured head bank, each
a three-token mean log probability. Test audit follows phase 104.
The legacy adj column denotes fixed head 168 here. The transfer is a
logit response including downstream effects. Per-window inference
uses no labels to choose a head. No parameter updates. Both donors
have shared ancestry and total 269,030,016 parameter slots.

Screening uses 32 windows × ten model calls, approximately 1.560
matrix TFLOPs. Testing a selected head uses 128 × five calls,
approximately 3.120 TFLOPs including controls. Each uses length 22
and three output projections. Pretraining exposure is unknown.
