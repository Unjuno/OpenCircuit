import sys
import hashlib, json, resource, runpy, time
from pathlib import Path
import torch as t
import numpy as np
from tokenizers import Tokenizer
from transformers import LlamaForCausalLM
from prompts import group, replace

sys.path.insert(0, "../82")
source = runpy.run_path("../82/run.py")
cfg = source["c"]
path = "/tmp/SmolLM2-135M"


split = sys.argv[1]
assert split in ("dev", "test")
phase = 105 if split == "dev" else 117
assert not set(cfg["dev"]) & set(cfg["test"])
if split == "test":
    assert Path("choice.json").exists()


def data():
    tok = Tokenizer.from_file(path + "/tokenizer.json")
    hashes = json.loads(Path(f"../{phase}/sources.json").read_text())
    rows = []
    for i in cfg[split]:
        f = Path(f"/tmp/books{phase}/{i}.txt")
        assert hashlib.sha256(f.read_bytes()).hexdigest() == hashes[str(i)]
        text = f.read_text(encoding="utf-8-sig")
        body = (
            text.split("*** START OF", 1)[1].split("\n", 1)[1].split("*** END OF", 1)[0]
        )
        ids = tok.encode(body, add_special_tokens=False).ids
        starts = np.linspace(0.15 * len(ids), 0.85 * len(ids), 4, dtype=int)
        for left, right in zip(starts, starts[1:]):
            mid = (left + right) // 2
            q = (left + mid) // 2
            j = left + 5 * (right - left) // 16
            group(ids, q, j - 3)
            rows.extend(x[:10] for x in group(ids, j, (mid + q) // 2 - 3))
    assert len(set(map(tuple, rows))) == 180
    other = Tokenizer.from_file(path + "-Instruct/tokenizer.json")
    assert tok.get_vocab(False) == other.get_vocab(False)
    return t.tensor(rows)


methods = ["base", "instruct", "mix", *map(str, cfg["bank"])]
names = methods


def paths(model, x):
    n = 3

    def logits(m):
        return m.lm_head(m.model(x, use_cache=False).last_hidden_state[:, -n:])

    a, b = model
    u, v = logits(a), logits(b)
    yield u
    yield v
    yield t.logaddexp(u.double().log_softmax(-1), v.double().log_softmax(-1))
    for h in cfg["bank"]:
        handle = b.model.layers[h].mlp.register_forward_hook(
            replace(n, a.model.layers[h].mlp)
        )
        try:
            d = logits(b)
        finally:
            handle.remove()
        yield d


def score(model, r):
    return t.column_stack(
        [
            z.double().log_softmax(-1).gather(2, r[:, 7:, None]).mean((1, 2))
            for z in paths(model, r[:, :9])
        ]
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
    layer = model[1].model.layers[14].mlp
    x = rows[:1, :9]
    ref = model[1].model(x, use_cache=False).last_hidden_state
    handle = layer.register_forward_hook(replace(3, layer))
    try:
        assert t.equal(ref, model[1].model(x, use_cache=False).last_hidden_state)
    finally:
        handle.remove()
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
