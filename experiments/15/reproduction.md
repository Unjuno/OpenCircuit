# Reproduce

Set up [phase 13](../13/reproduction.md) first. From experiments/15

    for i in 35 219; do
      curl -fsSL https://www.gutenberg.org/cache/epub/$i/pg$i.txt -o /tmp/$i.txt
    done
    sha256sum -c inputs.sha256
    python run.py
    python evaluate.py

US public domain texts from Project Gutenberg. Check local terms.
Use exact inputs. Rerun with a single writer to reuse complete cached
batches. evaluate.py can also recount the committed audit without weights.
