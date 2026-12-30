import sys
import hashlib, json, resource, runpy, time
from pathlib import Path
import torch as t
import numpy as np
from tokenizers import Tokenizer
from transformers import GPTNeoXForCausalLM
from prompts import group, remove_head

sys.path.insert(0, "../82")
source = runpy.run_path("../82/run.py")
cfg = source["c"]
path = "/tmp/14"


split = sys.argv[1]
assert split in ("train", "dev", "test")
if split == "test":
    assert Path("lock.json").is_file()
pair = json.loads(Path("choice.json").read_text())
weights = json.loads(Path("../154/choice.json").read_text())[0]


def train():
    tok = Tokenizer.from_file(path + "/tokenizer.json")
    hashes = json.loads(Path("../150/sources.json").read_text())
    assert not set(cfg["train"]) & set(cfg["test"])
    rows = []
    for i in cfg["train"]:
        d, sha = hashes[str(i)]
        f = Path(f"/tmp/books{d}/{i}.txt")
        assert hashlib.sha256(f.read_bytes()).hexdigest() == sha
        body = (
            f.read_text(encoding="utf-8-sig")
            .split("*** START OF", 1)[1]
            .split("\n", 1)[1]
            .split("*** END OF", 1)[0]
        )
        ids = tok.encode(body, add_special_tokens=False).ids
        for k in range(12):
            j = int((k + 0.92) * len(ids) / 12)
            rows.append(ids[j : j + 10])
    return t.tensor(rows)


def development():
    tok = Tokenizer.from_file(path + "/tokenizer.json")
    hashes = json.loads(Path("../167/sources.json").read_text())
    for phase in [150, 165]:
        assert not set(cfg["dev_books"]) & set(
            json.loads(Path(f"../{phase}/config.yaml").read_text())["test"]
        )
    rows = []
    for i in cfg["dev_books"]:
        f = Path(f"/tmp/{i}.txt")
        assert hashlib.sha256(f.read_bytes()).hexdigest() == hashes[str(i)]
        text = f.read_text(encoding="utf-8-sig")
        body = (
            text.split("*** START OF", 1)[1].split("\n", 1)[1].split("*** END OF", 1)[0]
        )
        ids = tok.encode(body, add_special_tokens=False).ids
        for k in range(12):
            old, j, end = [int((k + d) * len(ids) / 12) for d in [0.92, 0.97, 1.12]]
            assert old + 10 <= j and j + 10 <= min(end - 3, len(ids))
            rows.append(ids[j : j + 10])
    assert len(set(tuple(r[:7]) for r in rows)) == 192
    other = Tokenizer.from_file("/tmp/31/tokenizer.json")
    assert tok.get_vocab(False) == other.get_vocab(False)
    assert tok.get_vocab(False) == Tokenizer.from_file(
        "/tmp/70/tokenizer.json"
    ).get_vocab(False)
    return t.tensor(rows)


def data():
    if split == "dev":
        return development()
    if split == "train":
        return train()
    tok = Tokenizer.from_file(path + "/tokenizer.json")
    prior = json.loads(Path("../134/config.yaml").read_text())
    for phase in [150, 155]:
        assert not set(cfg["test"]) & set(
            json.loads(Path(f"../{phase}/config.yaml").read_text())["test"]
        )
    rows = []
    for i in cfg["test"]:
        folder = 105 if i in prior["dev"] else 117
        hashes = json.loads(Path(f"../{folder}/sources.json").read_text())
        f = Path(f"/tmp/books{folder}/{i}.txt")
        assert hashlib.sha256(f.read_bytes()).hexdigest() == hashes[str(i)]
        text = f.read_text(encoding="utf-8-sig")
        body = (
            text.split("*** START OF", 1)[1].split("\n", 1)[1].split("*** END OF", 1)[0]
        )
        ids = tok.encode(body, add_special_tokens=False).ids
        v = np.linspace(0.15 * len(ids), 0.85 * len(ids), 4, dtype=int)
        previous = []
        for l, r in zip(v, v[1:]):
            a = l + 7 * (r - l) // 16
            group(ids, a, a + 64)
            previous.append(a)
        for k in range(12):
            j = int((k + 0.43) * len(ids) / 12)
            assert all(
                abs(j - int((m + d) * len(ids) / 12)) >= 10
                for m in range(12)
                for d in [0.04, 0.73, 0.17, 0.34, 0.55, 0.85]
            )
            assert all(j + 10 <= a - 3 or j >= a + 64 for a in previous)
            rows.append(ids[j : j + 10])
    assert len(set(tuple(r[:7]) for r in rows)) == 288
    other = Tokenizer.from_file("/tmp/31/tokenizer.json")
    assert tok.get_vocab(False) == other.get_vocab(False)
    assert tok.get_vocab(False) == Tokenizer.from_file(
        "/tmp/70/tokenizer.json"
    ).get_vocab(False)
    return t.tensor(rows)


methods = ["14M", "31M", "70M", "equal", "intact", "always", "negative"]
names = [
    f"{step}_{j}"
    for step in range(3)
    for j in [
        *methods,
        *["hit_" + m for m in methods],
        *[f"feature{k}" for k in range(9)],
    ]
]


def paths(model, x):
    def logits(m):
        return m.embed_out(m.gpt_neox(x, use_cache=False).last_hidden_state[:, -1])

    u, v, w = map(logits, model)
    mix = t.logsumexp(t.stack([a.double().log_softmax(-1) for a in [u, v, w]]), 0)
    intact = t.logsumexp(
        t.stack(
            [
                a.double().log_softmax(-1) + np.log(wt)
                for a, wt in zip([u, v, w], weights)
            ]
        ),
        0,
    )

    def effect(region):
        handles = []
        try:
            for h in pair:
                layer = model[0].gpt_neox.layers[h // 4].attention.dense
                handles.append(
                    layer.register_forward_pre_hook(remove_head(h % 4, region))
                )
            return cfg["scale"] * (u.double() - logits(model[0]).double())
        finally:
            for handle in handles:
                handle.remove()

    lp = t.stack([u, v, w], 1).double().log_softmax(-1)
    entropy = -(lp.exp() * lp).sum(-1)
    top, idx = lp.topk(2)
    votes = idx[:, :, 0]
    agree = votes[:, [0, 0, 1]] == votes[:, [1, 2, 2]]
    features = t.cat([entropy, top[:, :, 0] - top[:, :, 1], agree], 1)
    delta = effect(slice(None))
    return t.stack([u, v, w, mix, intact, intact + delta, intact - delta], 1), features


def score(model, r):
    rows = []
    for j in range(7, 10):
        z, f = paths(model, r[:, :j])
        target = r[:, j, None]
        loss = (
            -z.log_softmax(-1)
            .gather(2, target[:, :, None].expand(-1, len(methods), 1))
            .squeeze(2)
        )
        rows.append(t.cat([loss, z.argmax(2) == target, f], 1))
    return t.cat(rows, 1).numpy()


@t.no_grad()
def main():
    start = time.monotonic()
    t.set_num_threads(3)
    rows = data()
    model = [
        (
            GPTNeoXForCausalLM.from_pretrained(
                folder, attn_implementation="eager", local_files_only=True
            )
            .eval()
            .requires_grad_(False)
        )
        for folder in (path, "/tmp/31", "/tmp/70")
    ]
    fingerprint = source["p"]["fingerprint"]
    expected = json.loads(Path("../70/environment.json").read_text())["frozen"]
    assert list(map(fingerprint, model)) == expected
    key = hashlib.sha256(
        rows.numpy().tobytes() + str((cfg, expected, t.__version__)).encode()
    )
    for file in (
        __file__,
        "prompts.py",
        "../154/choice.json",
        "choice.json",
        "../164/choice.json",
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
            np.save(
                cache / "tmp.npy",
                score(model, r),
            )
            (cache / "tmp.npy").replace(f)
        out.append(np.load(f))
        print(i, flush=True)
    assert list(map(fingerprint, model)) == expected
    np.savetxt(
        split + ".csv",
        np.concatenate(out),
        fmt="%.17g",
        delimiter=",",
        header=",".join(names),
        comments="",
    )
    Path(split + "_environment.json").write_text(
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
