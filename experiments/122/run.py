import sys
import hashlib, json, resource, runpy, time
from pathlib import Path
import torch as t
import numpy as np
from tokenizers import Tokenizer
from transformers import LlamaForCausalLM
from prompts import group, mask

sys.path.insert(0, "../82")
source = runpy.run_path("../82/run.py")
cfg = source["c"]
path = "/tmp/SmolLM2-135M"


def pair(a, b):
    return a[:10] + b[:10] + a[10:] + (b if a[:10] == a[13:23] else a)[7:10]


def data():
    tok = Tokenizer.from_file(path + "/tokenizer.json")
    hashes = json.loads(Path("sources.json").read_text())
    rows = []
    for i in cfg["books"]:
        f = Path(f"/tmp/books117/{i}.txt")
        assert hashlib.sha256(f.read_bytes()).hexdigest() == hashes[str(i)]
        text = f.read_text(encoding="utf-8-sig")
        body = (
            text.split("*** START OF", 1)[1].split("\n", 1)[1].split("*** END OF", 1)[0]
        )
        ids = tok.encode(body, add_special_tokens=False).ids
        starts = np.linspace(0.15 * len(ids), 0.85 * len(ids), 4, dtype=int)
        for left, right in zip(starts, starts[1:]):
            mid = (left + right) // 2
            j = (mid + right) // 2
            group(ids, mid, j - 3)
            a, *others = group(ids, j, right - 3)
            for b in others:
                rows.extend([pair(a, b), pair(b, a)])
    assert len(set(map(tuple, rows))) == 288
    other = Tokenizer.from_file(path + "-Instruct/tokenizer.json")
    assert tok.get_vocab(False) == other.get_vocab(False)
    return t.tensor(rows)


methods = ["base", "instruct", "mix", "self", "transfer"]
names = [mode + k for mode in ("hit_", "wrong_") for k in methods] + [
    "score_first",
    "score_second",
]


def paths(model, x):
    n = x.shape[1] - 29

    def logits(m):
        return m.lm_head(m.model(x, use_cache=False).last_hidden_state[:, -n:])

    a, b = model
    u, v = logits(a), logits(b)
    handle = a.model.layers[18].self_attn.o_proj.register_forward_pre_hook(mask(n))
    try:
        d = cfg["scale"] * (u - logits(a))
    finally:
        handle.remove()
    return [
        u,
        v,
        t.logaddexp(u.double().log_softmax(-1), v.double().log_softmax(-1)),
        u + d,
        v + d,
    ]


def select(m, r):
    pairs = r.reshape(-1, 4, 2, 36)
    x = pairs[:, :, 0, 10:20].reshape(-1, 10)
    lp = m.lm_head(
        m.model(x[:, :9], use_cache=False).last_hidden_state[:, -3:]
    ).log_softmax(-1)
    ranks = lp.gather(2, x[:, 7:10, None]).mean((1, 2)).reshape(-1, 4)
    return pairs[t.arange(len(pairs)), ranks.argmax(1)].reshape(-1, 36)


def score(model, r):
    prompt = r[:, :30]
    m = model[0]
    x = prompt[:, :20].reshape(-1, 10)
    lp = m.lm_head(
        m.model(x[:, :9], use_cache=False).last_hidden_state[:, -3:]
    ).log_softmax(-1)
    scores = lp.gather(2, x[:, 7:10, None]).mean((1, 2)).reshape(-1, 2)

    def check(y):
        bank = paths(model, t.cat([prompt, y[:, :2]], 1))
        return (t.stack([z.argmax(-1) for z in bank], 1) == y[:, None, :]).all(2)

    return t.column_stack([check(r[:, 30:33]), check(r[:, 33:36]), scores]).numpy()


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
        "prompts.py",
        "../97/summary.json",
        "../82/run.py",
        "../82/ranking.py",
    ):
        key.update(Path(file).read_bytes())
    cache = Path("/tmp") / key.hexdigest()
    cache.mkdir(exist_ok=True)
    out = []
    for i, r in enumerate(rows.split(cfg["batch"] * 4)):
        f = cache / f"{i}.npy"
        if not f.exists():
            np.save(cache / "tmp.npy", score(model, select(model[0], r)))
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
