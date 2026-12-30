# Reproduction

Use a disposable checkout and clean Linux /tmp. From experiments/11 with Python 3.12

    python -m pip install -r ../../requirements.txt
    python -m pip install torch==2.16.0 --index-url https://download.pytorch.org/whl/cpu
    python -m pip install transformers==4.49.0 tokenizers==0.21.4 safetensors==0.8.0
    bash fetch.sh
    sha256sum -c inputs.sha256
    export OPENBLAS_NUM_THREADS=1
    python -m unittest
    python check10.py
    python run.py
    python evaluate.py
    python run.py --fresh
    python followup.py
    python costs.py
    python verify11.py

fetch.sh checks exact source bytes before placing files in /tmp. Main URLs
and Gutenberg cache editions can change. Stop on hash mismatch and recover
matching files or register a new run. The models are
[14m](https://huggingface.co/EleutherAI/pythia-14m) and
[31m](https://huggingface.co/EleutherAI/pythia-31m), tagged Apache-2.0
(retain license and applicable notices on redistribution, identify changes).
No weights or books included. Project Gutenberg ebooks
[1342](https://www.gutenberg.org/ebooks/1342), [11](https://www.gutenberg.org/ebooks/11)
and [84](https://www.gutenberg.org/ebooks/84) have US public-domain text.
Check local copyright and Gutenberg terms when obtaining editions.

Rerunning overwrites tables. Keep NPZ files local. Restart the same run
command after interruption to reuse complete batches under /tmp/<cache hash>.
A source change invalidates the key, including the follow-up CLI addition
after the first run. Timing and hashes of cache keys can therefore differ.
Use a single writer. check10.py independently regenerates seed 1201 in
temporary storage using published thresholds and checks every policy field
for local_both/net. No other phase 10 bank was retrained here.
