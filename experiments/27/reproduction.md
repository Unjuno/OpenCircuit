# From experiments/27

Use Python 3.12, torch 2.16.0 CPU, transformers 4.49.0, tokenizers
0.21.4, safetensors 0.8.0 and NumPy 2.3.5. Use a clean /tmp and one
writer. No Pythia inputs required.

    bash fetch.sh
    python -m unittest
    python run.py
    python evaluate.py
    python verify.py

Both [base](https://huggingface.co/HuggingFaceTB/SmolLM2-135M) and
[Instruct](https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct)
are marked Apache-2.0. Retain license and applicable notices and
identify changes when redistributing. No weights included. URLs can
change. Require exact hashes. Restart the same command after interruption
to reuse complete scored batches. The calibration bank is rebuilt.
The evaluation and independent recount use only published hits.
