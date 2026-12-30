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
    for i in cfg["books"]:
        f = Path(f"/tmp/books105/{i}.txt")
        assert hashlib.sha256(f.read_bytes()).hexdigest() == hashes[str(i)]
        text = f.read_text(encoding="utf-8-sig")
        body = (
            text.split("*** START OF", 1)[1].split("\n", 1)[1].split("*** END OF", 1)[0]
        )
        ids = tok.encode(body, add_special_tokens=False).ids
        starts = np.linspace(0.1 * len(ids), 0.9 * len(ids), 16, dtype=int)
        q = (7 * starts[:-1] + starts[1:]) // 8
        upper = (3 * starts[:-1] + starts[1:]) // 4
        assert (q >= starts[:-1] + 23).all() and (q + 23 <= upper).all()
        if i in cfg["books"][:4]:
            prev = np.linspace(0.1 * len(ids), 0.9 * len(ids), 8, dtype=int)
            assert np.abs(q[:, None] - prev).min() >= 23
        starts = q
        rows.extend(ids[j : j + 23] for j in starts)
    assert len(set(map(tuple, rows))) == 180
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


from intervention import zero_output, donor_features

names = [
    "entropy",
    "top",
    "gap",
    "donor_entropy",
    "agree",
    "js",
    "base",
    "small",
    "mix",
    "instruct",
    "base_hit",
    "small_hit",
    "mix_hit",
    "instruct_hit",
]


def score(model, r):
    base, inst = model
    x = r[:, :22]
    u = logits(base, x).double()
    lp = u.log_softmax(-1)
    top = lp.topk(2).values
    features = [-(lp.exp() * lp).sum(-1), top[..., 0], top[..., 0] - top[..., 1]]
    v = logits(inst, x).double()
    other = v.log_softmax(-1)
    features.extend(donor_features(lp, other))
    hook = inst.model.layers[29].mlp.register_forward_hook(zero_output)
    try:
        d = cfg["scale"] * (v - logits(inst, x).double())
    finally:
        hook.remove()
    paths = [
        lp,
        (u + 0.1 * d).log_softmax(-1),
        t.logaddexp(lp, other) - np.log(2),
        other,
    ]
    ref = r[:, 20:]
    return (
        t.stack(
            features
            + [p.gather(-1, ref[..., None]).squeeze(-1) for p in paths]
            + [p.argmax(-1) == ref for p in paths],
            -1,
        )
        .reshape(-1, 14)
        .numpy()
    )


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
        header=",".join(names),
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
