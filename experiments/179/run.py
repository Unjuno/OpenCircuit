import sys
import hashlib, json, resource, runpy, time
from pathlib import Path
import torch as t
import numpy as np
from tokenizers import Tokenizer
from transformers import LlamaForCausalLM
from intervention import silence

sys.path.insert(0, "../82")
source = runpy.run_path("../82/run.py")
cfg = source["c"]
path = "/tmp/SmolLM2-135M"


split = sys.argv[1]
assert split in ("train", "calval", "test")
if split == "test":
    assert Path("lock.json").exists()


def train():
    tok = Tokenizer.from_file(path + "/tokenizer.json")
    rows = []
    for i in cfg[split]:
        if split == "train":
            d, sha = json.loads(Path("../150/sources.json").read_text())[str(i)]
            f = Path(f"/tmp/books{d}/{i}.txt")
        elif split == "calval":
            sha = json.loads(Path("../167/sources.json").read_text())[str(i)]
            f = Path(f"/tmp/{i}.txt")
        else:
            d = (
                105
                if i in json.loads(Path("../134/config.yaml").read_text())["dev"]
                else 117
            )
            sha = json.loads(Path(f"../{d}/sources.json").read_text())[str(i)]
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
            j = int((k + (0.92 if split == "train" else 0.63)) * len(ids) / 12)
            rows.append(ids[j : j + 10])
    return t.tensor(rows)


def score(model, r):
    def logits(m):
        h = m.model(r[:, :9], use_cache=False).last_hidden_state[:, 6:9]
        return m.lm_head(h).double()

    base, ins = model
    u, v = logits(base), logits(ins)
    mix = t.logaddexp(u.log_softmax(-1), v.log_softmax(-1)) - np.log(2)

    def stats(z):
        lp = z.log_softmax(-1)
        return t.cat(
            [-lp.gather(2, r[:, 7:, None]).squeeze(2), z.argmax(2) == r[:, 7:]], 1
        )

    cols = [stats(z) for z in [u, v, mix]]
    for h in cfg["bank"]:
        handle = ins.model.layers[h].mlp.register_forward_hook(silence)
        try:
            masked = logits(ins)
        finally:
            handle.remove()
        d = cfg["scale"] * (v - masked)
        plus = u + d
        cols.extend(stats(z) for z in [plus, u - d])
        a, b = u.argmax(2), plus.argmax(2)
        feats = []
        for z in [u, v, plus]:
            lp = z.log_softmax(-1)
            top = z.topk(2).values
            feats.extend([top[:, :, 0] - top[:, :, 1], -(lp.exp() * lp).sum(2)])
        for z in [v, mix]:
            vote = z.argmax(2)
            feats.extend([vote == a, vote == b])
        cols.extend([a != b, *feats])
    return t.cat(cols, 1).numpy()


@t.no_grad()
def main():
    names = [
        f"{m}_{i}"
        for m in [
            "base_loss",
            "base_hit",
            "ins_loss",
            "ins_hit",
            "mean_loss",
            "mean_hit",
            "plus_loss",
            "plus_hit",
            "minus_loss",
            "minus_hit",
            "diff",
            *[f"f{k}" for k in range(10)],
        ]
        for i in range(3)
    ]
    start = time.monotonic()
    t.set_num_threads(3)
    for folder in [path, path + "-Instruct"]:
        assert (
            hashlib.sha256(Path(folder, "tokenizer.json").read_bytes()).hexdigest()
            == cfg["tokenizer"]
        )
    rows = train()
    assert len(set(map(tuple, rows[:, :7].tolist()))) == len(cfg[split]) * 12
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
        "../154/choice.json",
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
