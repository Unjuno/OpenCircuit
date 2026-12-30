Stage 183 models and source books from 150 for 184, 134 for 185,
167 for 187. Use committed upstream caches and locks. Run here

    python -m unittest
    python run.py
    python evaluate.py

Use evaluate.py --save to regenerate in a scratch checkout.
One writer resumes interrupted batches under /tmp. Phase 184
checks training paths against 183. Phase 187 uses both 184 and
186 weights. The projected donor score is not native generation.
