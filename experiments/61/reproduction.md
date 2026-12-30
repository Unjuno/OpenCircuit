Use phase 58 software, models and both development files. In this
folder retrieve the remaining Project Gutenberg editions (US public
domain, check local terms). No text or model files are redistributed.

    for i in 161 4300; do
      curl -fsSL https://www.gutenberg.org/cache/epub/$i/pg$i.txt -o /tmp/$i.txt
    done
    sha256sum -c inputs.sha256
    python -m unittest
    python run.py
    python evaluate.py --save

Use a single writer to resume completed batches. Run python evaluate.py
alone for the public selection and outcome recount. Stage cache names
include the data, software version, config, model hashes and source.
