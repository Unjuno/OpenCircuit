Use phase 67 dependencies and models. In this directory

    for i in 1184 1399; do
      curl -fsSL https://www.gutenberg.org/cache/epub/$i/pg$i.txt -o /tmp/$i.txt
    done
    sha256sum -c inputs.sha256
    python -m unittest
    python run.py
    python evaluate.py --save

Project Gutenberg US public-domain texts of The Count of Monte Cristo
and Anna Karenina are not included. Check local terms. Inference can
resume with a single writer. Recount using python evaluate.py alone.
