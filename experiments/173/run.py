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


import itertools

split = "test"
pairs = list(itertools.combinations(cfg["bank"], 2))
names = [
    f"{i}_{j}_{field}"
    for i, j in pairs
    for field in ["recipient", "first", "second", "add", "joint", "rms"]
]


def data():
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
            j = int((k + 0.73) * len(ids) / 12)
            assert all(
                abs(j - int((m + d) * len(ids) / 12)) >= 10
                for m in range(12)
                for d in [0.17, 0.34, 0.55, 0.85]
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


def paths(model, x, target):
    def logits(m):
        return m.embed_out(m.gpt_neox(x, use_cache=False).last_hidden_state[:, -1])

    u, w = map(logits, model)

    def effect(heads):
        handles = []
        try:
            for h in heads:
                layer = model[0].gpt_neox.layers[h // 4].attention.dense
                handles.append(layer.register_forward_pre_hook(remove_head(h % 4)))
            return cfg["scale"] * (u.double() - logits(model[0]).double())
        finally:
            for handle in handles:
                handle.remove()

    def loss(z):
        return -z.double().log_softmax(1).gather(1, target[:, None]).squeeze(1)

    single = {h: effect([h]) for h in cfg["bank"]}
    base = loss(w)
    losses = {h: loss(w + single[h]) for h in cfg["bank"]}
    cols = []
    for i, j in pairs:
        both = effect([i, j])
        a, b = single[i], single[j]
        cols.extend(
            [
                base,
                losses[i],
                losses[j],
                loss(w.double() + a + b),
                loss(w + both),
                (both - a - b).std(1, unbiased=False),
            ]
        )
    return t.column_stack(cols)


def score(model, r):
    return (
        t.stack([paths(model, r[:, :j], r[:, j]) for j in range(7, 10)]).mean(0).numpy()
    )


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
        for folder in (path, "/tmp/70")
    ]
    fingerprint = source["p"]["fingerprint"]
    expected = json.loads(Path("../70/environment.json").read_text())["frozen"][::2]
    assert list(map(fingerprint, model)) == expected
    key = hashlib.sha256(
        rows.numpy().tobytes() + str((cfg, expected, t.__version__)).encode()
    )
    for file in (
        __file__,
        "prompts.py",
        "../154/choice.json",
        "config.yaml",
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
