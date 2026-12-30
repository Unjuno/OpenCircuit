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
assert split in ("train", "test")
if split == "test":
    assert Path("choice.json").exists()


def data():
    if split == "train":
        old = json.loads(Path("../150/config.yaml").read_text())
        hashes = json.loads(Path("../150/sources.json").read_text())
        tok = Tokenizer.from_file(path + "/tokenizer.json")
        rows = []
        assert not set(old["test"]) & set(cfg["test"])
        for i in old["test"]:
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
    tok = Tokenizer.from_file(path + "/tokenizer.json")
    hashes = json.loads(Path("sources.json").read_text())
    rows = []
    for i in cfg["test"]:
        f = Path(f"/tmp/{i}.txt")
        assert hashlib.sha256(f.read_bytes()).hexdigest() == hashes[str(i)]
        text = f.read_text(encoding="utf-8-sig")
        body = (
            text.split("*** START OF", 1)[1].split("\n", 1)[1].split("*** END OF", 1)[0]
        )
        ids = tok.encode(body, add_special_tokens=False).ids
        for k in range(12):
            before, j, end = [int((k + d) * len(ids) / 12) for d in (0.37, 0.45, 0.53)]
            group(ids, before, j - 25)
            assert j + 10 <= end - 3
            rows.append(ids[j - 25 : j + 10])
    assert len(set(tuple(r[25:32]) for r in rows)) == 192
    other = Tokenizer.from_file("/tmp/31/tokenizer.json")
    assert tok.get_vocab(False) == other.get_vocab(False)
    assert tok.get_vocab(False) == Tokenizer.from_file(
        "/tmp/70/tokenizer.json"
    ).get_vocab(False)
    return t.tensor(rows)


lengths = [7] if split == "train" else [7, 32]
names = [
    f"{n}_{h}_{i}" for n in lengths for h in ["70M", *cfg["bank"]] for i in range(3)
]


def score(model, r):
    a, b = model

    def logits(m):
        return m.embed_out(m.gpt_neox(x, use_cache=False).last_hidden_state[:, -1])

    values = []
    for n in lengths:
        steps = []
        for i in range(3):
            x = r[:, -n - 3 : -3 + i]
            u, v = logits(a), logits(b)

            def loss(z):
                return (
                    -z.double().log_softmax(1).gather(1, r[:, -3 + i, None]).squeeze(1)
                )

            out = [loss(v)]
            for h in cfg["bank"]:
                hook = a.gpt_neox.layers[
                    h // 4
                ].attention.dense.register_forward_pre_hook(remove_head(h % 4))
                try:
                    out.append(loss(v + cfg["scale"] * (u - logits(a))))
                finally:
                    hook.remove()
            steps.append(t.stack(out, 1))
        values.append(t.stack(steps, 2).flatten(1))
    return t.column_stack(values).numpy()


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
