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
            j = (left + right) // 2
            group(ids, left, j - 3)
            rows.extend(group(ids, j, right - 3))
    assert len(set(map(tuple, rows))) == 180
    other = Tokenizer.from_file(path + "-Instruct/tokenizer.json")
    assert tok.get_vocab(False) == other.get_vocab(False)
    return t.tensor(rows)


methods = ["base", "instruct", "mix", "self", "transfer"]
names = [mode + k for mode in ("hit_", "copy_") for k in methods] + [
    "prefix1",
    "prefix2",
    "prefix3",
    "visible",
]


def paths(model, x):
    n = x.shape[1] - 19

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


def rollout(model, prompt, active):
    x = prompt
    for _ in range(3):
        bank = paths(model, x)
        token = t.where(active, bank[4][:, -1].argmax(-1), bank[3][:, -1].argmax(-1))
        x = t.cat([x, token[:, None]], 1)
    return x[:, 20:]


def score(model, r):
    prompt = r[:, :20]
    m = model[0]
    lp = m.lm_head(
        m.model(prompt[:, :9], use_cache=False).last_hidden_state[:, -3:]
    ).log_softmax(-1)
    visible = lp.gather(2, prompt[:, 7:10, None]).mean((1, 2))
    scores = visible.reshape(-1, 5)
    best = 1 + scores[:, 1:].argmax(1)
    idx = (
        5 * t.arange(len(best))[:, None] + t.stack([best * 0, best * 0 + 1, best], 1)
    ).flatten()
    visible = visible[idx]
    r = r[idx]
    prompt = prompt[idx]
    active = visible > json.loads(Path("../97/summary.json").read_text())["threshold"]
    generated = rollout(model, prompt, active)
    truth = r[:, 20:]
    shown = prompt[:, 7:10]

    def check(target):
        x = t.cat([prompt, target[:, :2]], 1)
        pred = t.stack([z.argmax(-1) for z in paths(model, x)], 1)
        hits = (pred == target[:, None, :]).all(2)
        assert t.equal(
            t.where(active, hits[:, 4], hits[:, 3]), (generated == target).all(1)
        )
        return hits

    return t.column_stack(
        [check(truth), check(shown), (generated == truth).cumprod(1), visible]
    ).numpy()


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
