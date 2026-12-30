import time, resource, sys, json, runpy, hashlib
from pathlib import Path
import torch as t
import numpy as np
from transformers import GPTNeoXForCausalLM

from data import pairs
from tokenizers import Tokenizer


def greedy(models, x):
    caches = [None] * len(models)
    ids = []
    for _ in range(3):
        probs = []
        for i, m in enumerate(models):
            state = m.gpt_neox(x, past_key_values=caches[i], use_cache=True)
            caches[i] = state.past_key_values
            probs.append(
                m.embed_out(state.last_hidden_state[:, -1]).double().softmax(-1)
            )
        x = sum(probs).argmax(-1, keepdim=True)
        ids.append(x)
    return t.cat(ids, 1)


@t.no_grad()
def main():
    start = time.monotonic()
    t.set_num_threads(2)
    s = runpy.run_path("../207/run.py")
    nets = [
        GPTNeoXForCausalLM.from_pretrained(
            f"/tmp/{i}", attn_implementation="eager", local_files_only=True
        )
        .eval()
        .requires_grad_(False)
        for i in [14, 70]
    ]
    fingerprint = s["source"]["p"]["fingerprint"]
    expected = json.loads(Path("../70/environment.json").read_text())["frozen"][::2]
    assert list(map(fingerprint, nets)) == expected

    prompts = pairs("timing_test")

    def encode(name):
        tok = Tokenizer.from_file(f"/tmp/{name}/tokenizer.json")

        def ids(s):
            return tok.encode(s, add_special_tokens=False).ids

        assert all(
            len(ids(q)) == 41 and len(ids(y)) == 3 and ids(q + y) == ids(q) + ids(y)
            for q, y in prompts
        )
        return t.tensor([ids(q + y) for q, y in prompts])

    rows = encode(14)
    assert t.equal(rows, encode(70))
    key = hashlib.sha256(
        Path(__file__).read_bytes()
        + rows.numpy().tobytes()
        + str((expected, t.__version__)).encode()
    )
    cache = Path("/tmp") / key.hexdigest()
    cache.mkdir(exist_ok=True)
    out = []
    for i, r in enumerate(rows.split(32)):
        p = cache / f"{i}.npy"
        if not p.exists():
            pred = t.cat(
                [greedy(group, r[:, :41]) for group in (nets[:1], nets[1:], nets)], 1
            )
            np.save(cache / "tmp.npy", t.column_stack([r[:, 41:], pred]).numpy())
            (cache / "tmp.npy").replace(p)
        out.append(np.load(p))
        print(i, flush=True)
    np.savetxt("controls.csv", np.vstack(out), delimiter=",", fmt="%d")
    assert list(map(fingerprint, nets)) == expected
    Path("environment.json").write_text(
        json.dumps(
            dict(
                seconds=time.monotonic() - start,
                peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                frozen=expected,
                updated=0,
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
