import sys
import hashlib, json, resource, runpy, time
from pathlib import Path
import torch as t
import numpy as np
from tokenizers import Tokenizer
from transformers import LlamaForCausalLM
from intervention import mask

sys.path.insert(0, "../82")
source = runpy.run_path("../82/run.py")
cfg = source["c"]
path = "/tmp/SmolLM2-135M"


def data():
    def sig(seed, n):
        rng = np.random.default_rng(seed)
        return {
            tuple(sorted(zip(*(rng.choice(16, 3, replace=False) for _ in range(3)))))
            for _ in range(n)
        }

    for seed in (8201, 8401, 8501, 8601, 8801, 8901):
        assert not sig(cfg["seed"], 64) & sig(seed, 768)
    rows = source["tables"]()[:256]
    old = Tokenizer.from_file("/tmp/14/tokenizer.json")
    tok = Tokenizer.from_file(path + "/tokenizer.json")
    texts = [old.decode(r) for r in rows.tolist()]
    tokens = [r.ids for r in tok.encode_batch(texts, add_special_tokens=False)]
    assert all(len(r) == 23 and tok.decode(r) == s for r, s in zip(tokens, texts))
    return t.tensor(tokens)


def logits(m, x, head=None):
    handle = None
    if head is not None:
        handle = m.model.layers[head // 9].self_attn.o_proj.register_forward_pre_hook(
            mask(head)
        )
    try:
        return m.lm_head(m.model(x, use_cache=False).last_hidden_state[:, -3:])
    finally:
        if handle is not None:
            handle.remove()


def rank(m, prompt):
    values = source["candidates"](prompt)
    scores = []
    for val in values.unbind(1):
        x = t.cat([prompt, val[:, :2]], 1)
        u = logits(m, x)
        deleted = logits(m, x, cfg["head"])
        z = [u, deleted, u + cfg["scale"] * (u - deleted)]
        scores.append(
            t.stack(
                [
                    v.log_softmax(-1).gather(2, val.unsqueeze(2)).sum(1).squeeze(1)
                    for v in z
                ],
                1,
            )
        )
    return t.stack(scores, 2).log_softmax(2).flatten(1)


@t.no_grad()
def main():
    start = time.monotonic()
    t.set_num_threads(3)
    rows = data()
    model = (
        LlamaForCausalLM.from_pretrained(
            path, attn_implementation="eager", local_files_only=True
        )
        .eval()
        .requires_grad_(False)
    )
    fingerprint = source["p"]["fingerprint"]
    expected = json.loads(Path("../27/environment.json").read_text())["frozen"][0]
    assert fingerprint(model) == expected
    key = hashlib.sha256(
        rows.numpy().tobytes() + str((cfg, expected, t.__version__)).encode()
    )
    for file in (__file__, "intervention.py", "../82/run.py", "../82/ranking.py"):
        key.update(Path(file).read_bytes())
    cache = Path("/tmp") / key.hexdigest()
    cache.mkdir(exist_ok=True)
    out = []
    for i, r in enumerate(rows.split(cfg["batch"])):
        f = cache / f"{i}.npy"
        if not f.exists():
            pred = rank(model, r[:, :20])
            ref = (source["candidates"](r[:, :20]) == r[:, None, 20:]).all(2)
            assert (ref.sum(1) == 1).all()
            np.save(
                cache / "tmp.npy", t.column_stack([pred, ref.long().argmax(1)]).numpy()
            )
            (cache / "tmp.npy").replace(f)
        out.append(np.load(f))
        print(i, flush=True)
    assert fingerprint(model) == expected
    np.savetxt(
        "audit.csv",
        np.concatenate(out),
        fmt="%.10g",
        delimiter=",",
        header=",".join(
            [k + str(i) for k in ("base", "deleted", "self") for i in range(3)]
            + ["reference"]
        ),
        comments="",
    )
    Path("environment.json").write_text(
        json.dumps(
            dict(
                cache=str(cache),
                torch=t.__version__,
                seconds=time.monotonic() - start,
                peak_kib=resource.getrusage(0).ru_maxrss,
                frozen=expected,
                parameters=sum(p.numel() for p in model.parameters()),
                updated=0,
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
