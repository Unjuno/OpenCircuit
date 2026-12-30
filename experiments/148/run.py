import sys
import hashlib, json, resource, runpy, time
from pathlib import Path
import torch as t
import numpy as np
from tokenizers import Tokenizer
from transformers import GPTNeoXForCausalLM
from prompts import group, mask

sys.path.insert(0, "../82")
source = runpy.run_path("../82/run.py")
cfg = source["c"]
path = "/tmp/14"


split = sys.argv[1]
assert split in ("test",)
phase = 94
assert not set(cfg["dev"]) & set(cfg["test"])
if split == "test":
    assert Path("../136/choice.json").exists()


def data():
    tok = Tokenizer.from_file(path + "/tokenizer.json")
    hashes = json.loads(Path("sources.json").read_text())
    rows = []
    for i in cfg[split]:
        f = Path(f"/tmp/books{hashes[str(i)][0]}/{i}.txt")
        assert hashlib.sha256(f.read_bytes()).hexdigest() == hashes[str(i)][1]
        text = f.read_text(encoding="utf-8-sig")
        body = (
            text.split("*** START OF", 1)[1].split("\n", 1)[1].split("*** END OF", 1)[0]
        )
        ids = tok.encode(body, add_special_tokens=False).ids
        offsets = [0.12, 0.24, 0.37, 0.53, 0.67, 0.81]
        starts = [int((k + d) * len(ids) / 12) for k in range(12) for d in offsets]
        for idx, (j, q) in enumerate(zip(starts, starts[1:] + [len(ids)])):
            g = group(ids, j, q - 3, unique=offsets[idx % 6] != 0.81)
            if offsets[idx % 6] == 0.37:
                rows.extend(x[:10] for x in g)
    assert len(set(map(tuple, rows))) == 60 * len(cfg[split])
    other = Tokenizer.from_file("/tmp/31/tokenizer.json")
    assert tok.get_vocab(False) == other.get_vocab(False)
    assert tok.get_vocab(False) == Tokenizer.from_file(
        "/tmp/70/tokenizer.json"
    ).get_vocab(False)
    return t.tensor(rows)


names = ["14M", "31M", "70M", "mix"] + [
    f"{d}_{h}" for d in [14, 31] for h in cfg["bank"]
]


def paths(model, x):
    n = 3

    def logits(m):
        return m.embed_out(m.gpt_neox(x, use_cache=False).last_hidden_state[:, -n:])

    u, v, w = map(logits, model)
    yield u
    yield v
    yield w
    yield t.logsumexp(t.stack([a.double().log_softmax(-1) for a in [u, v, w]]), 0)
    for donor, ref in zip(model[:2], [u, v]):
        for h in cfg["bank"]:
            handle = donor.gpt_neox.layers[h].mlp.register_forward_hook(mask(n))
            try:
                delta = cfg["scale"] * (ref - logits(donor))
            finally:
                handle.remove()
            yield w + delta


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
