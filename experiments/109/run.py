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
    tok = Tokenizer.from_file(path + "/tokenizer.json")
    hashes = json.loads(Path("sources.json").read_text())
    rows = []
    for i in cfg["books"][4:]:
        f = Path(f"/tmp/books105/{i}.txt")
        assert hashlib.sha256(f.read_bytes()).hexdigest() == hashes[str(i)]
        text = f.read_text(encoding="utf-8-sig")
        body = (
            text.split("*** START OF", 1)[1].split("\n", 1)[1].split("*** END OF", 1)[0]
        )
        ids = tok.encode(body, add_special_tokens=False).ids
        starts = np.linspace(0.1 * len(ids), 0.9 * len(ids), 16, dtype=int)
        mid = (starts[:-1] + starts[1:]) // 2
        q = (3 * starts[:-1] + starts[1:]) // 4
        assert (q >= starts[:-1] + 23).all() and (q + 23 <= mid).all()
        starts = q
        rows.extend(ids[j : j + 23] for j in starts)
    assert len(set(map(tuple, rows))) == 120
    other = Tokenizer.from_file(path + "-Instruct/tokenizer.json")
    assert tok.get_vocab(False) == other.get_vocab(False)
    return t.tensor(rows)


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


from intervention import zero_output, decompose

names = ["base", "instruct", "mix", "self", "forward", "reverse", "small"]


def score(model, r):
    base, inst = model
    x = r[:, :22]
    ref = r[:, 20:]
    u, v = [logits(m, x).double() for m in model]

    def direction(m, z):
        hook = m.model.layers[29].mlp.register_forward_hook(zero_output)
        try:
            return cfg["scale"] * (z - logits(m, x).double())
        finally:
            hook.remove()

    d = direction(inst, v)
    b = direction(base, u)
    paths = [z.log_softmax(-1) for z in (u, v, u + 0.1 * b, u + d, u - d, u + 0.1 * d)]
    paths.insert(2, t.logaddexp(*paths[:2]) - np.log(2))
    out = []
    for lp in paths:
        out.extend(
            [lp.gather(2, ref.unsqueeze(2)).squeeze(2), (lp.argmax(2) == ref).all(1)]
        )
    out.extend(decompose(u, d, ref))
    return t.column_stack(out).numpy()


@t.no_grad()
def main():
    start = time.monotonic()
    t.set_num_threads(3)
    rows = data()
    model = [
        (
            LlamaForCausalLM.from_pretrained(
                folder, attn_implementation="eager", local_files_only=True
            )
            .eval()
            .requires_grad_(False)
        )
        for folder in (path, path + "-Instruct")
    ]
    fingerprint = source["p"]["fingerprint"]
    expected = json.loads(Path("../27/environment.json").read_text())["frozen"]
    assert list(map(fingerprint, model)) == expected
    key = hashlib.sha256(
        rows.numpy().tobytes() + str((cfg, expected, t.__version__)).encode()
    )
    for file in (
        __file__,
        "intervention.py",
        "../82/run.py",
        "../82/ranking.py",
    ):
        key.update(Path(file).read_bytes())
    cache = Path("/tmp") / key.hexdigest()
    cache.mkdir(exist_ok=True)
    out = []
    for i, r in enumerate(rows.split(cfg["batch"])):
        f = cache / f"{i}.npy"
        if not f.exists():
            np.save(cache / "tmp.npy", score(model, r))
            (cache / "tmp.npy").replace(f)
        out.append(np.load(f))
        print(i, flush=True)
    assert list(map(fingerprint, model)) == expected
    np.savetxt(
        "audit.csv",
        np.concatenate(out),
        fmt="%.17g",
        delimiter=",",
        header=",".join(k + j for k in names for j in ("1", "2", "3", "hit"))
        + ",s1,s2,s3,kl1,kl2,kl3",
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
                parameters=sum(p.numel() for m in model for p in m.parameters()),
                updated=0,
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
