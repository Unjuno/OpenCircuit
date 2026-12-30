Use the public model IDs and revisions in sources.json. For each
key download config.json, tokenizer.json and model.safetensors
from https://huggingface.co/{id}/resolve/{revision}/{filename}
to /tmp/oc-{key}/. Files initially retrieved from main, pinned
by content in manifest.json. Verify before loading. The model
cards list MIT for GPT-2 and Apache-2.0 for DistilGPT2. No weights
redistributed. Preserve the respective license, notice and
attribution requirements on any separate redistribution.

Run python -m unittest, python run.py and python evaluate.py here
in a scratch copy with the phase 27 Python stack. NumPy and 322
archive suffice for offline scoring. Generated token blocks follow
results order, 12 per path. GPT-2 reference paper by Radford et al.
https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf
