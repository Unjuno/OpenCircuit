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
assert split in ("pilot", "test")


def data():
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
            before, j, end = [int((k + d) * len(ids) / 12) for d in (0.81, 0.92, 1)]
            group(ids, before, j - 3)
            assert j + 10 <= end
            if split == "test":
                rows.append(ids[j : j + 10])
        if split == "pilot":
            j = int(0.04 * len(ids) / 12)
            assert j + 10 < int(0.12 * len(ids) / 12) - 3
            rows.append(ids[j : j + 10])
    assert len(set(tuple(r[:7]) for r in rows)) == len(rows)
    other = Tokenizer.from_file("/tmp/31/tokenizer.json")
    assert tok.get_vocab(False) == other.get_vocab(False)
    assert tok.get_vocab(False) == Tokenizer.from_file(
        "/tmp/70/tokenizer.json"
    ).get_vocab(False)
    return t.tensor(rows)


methods = ["14M", "31M", "70M", "mix"] + [f"layer{h}" for h in cfg["bank"]] + ["gate"]
names = [f"{m}_nll{i}" for m in methods for i in [1, 2, 3]]
assert split == "test" and Path("choice.json").exists()


def select(z):
    v, i = z.topk(2, dim=-1)
    gap = v[:, :, 0] - v[:, :, 1]
    offer = gap[:, 4:].masked_fill(i[:, 4:, 0] == i[:, 2, None, 0], -t.inf)
    best, k = offer.max(1)
    return t.where(best > gap[:, 2], 4 + k, 2)


def paths(model, x):
    def logits(m):
        return m.embed_out(m.gpt_neox(x, use_cache=False).last_hidden_state[:, -1])

    u, v, w = map(logits, model)
    mix = t.logsumexp(t.stack([a.double().log_softmax(-1) for a in [u, v, w]]), 0)
    out = [u, v, w, mix]
    for h in cfg["bank"]:
        handle = model[0].gpt_neox.layers[h].mlp.register_forward_hook(mask(1))
        try:
            out.append(w + cfg["scale"] * (u - logits(model[0])))
        finally:
            handle.remove()
    z = t.stack(out, 1)
    j = select(z)
    return t.cat([z, z[t.arange(len(x)), j, None]], 1), j


def score(model, r):
    a = []
    for step in range(3):
        z, _ = paths(model, r[:, : 7 + step])
        a.append(
            -z.log_softmax(2)
            .gather(2, r[:, 7 + step, None, None].expand(-1, len(methods), 1))
            .squeeze(2)
        )
    return t.stack(a, 2).flatten(1).numpy()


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
