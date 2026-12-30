import sys
import hashlib, json, resource, runpy, time
from pathlib import Path
import torch as t
import numpy as np
from tokenizers import Tokenizer
from transformers import LlamaForCausalLM
from intervention import remove_head
from bridge import encode, indices, project, shift
from transformers import GPTNeoXForCausalLM

sys.path.insert(0, "../82")
source = runpy.run_path("../82/run.py")
cfg = source["c"]
path = "/tmp/SmolLM2-135M"


def train():
    tok = Tokenizer.from_file(path + "/tokenizer.json")
    first = json.loads(Path("../134/config.yaml").read_text())["dev"]
    assert not set(cfg["train"]) & set(cfg["test"])
    rows = []
    for i in cfg["test"]:
        d = 105 if i in first else 117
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
            j = int((k + 0.49) * len(ids) / 12)
            n = len(ids)
            assert int((k + 0.63) * n / 12) >= j + 10
            for a in np.linspace(0.15 * n, 0.85 * n, 4, dtype=int):
                assert j + 10 <= a - 3 or j >= a + 64, (i, j, a)
            if i in first:
                for count in [8, 16]:
                    for a in np.linspace(0.1 * n, 0.9 * n, count, dtype=int):
                        assert j + 10 <= a or j >= a + 23, (i, j, a)
            rows.append(ids[j : j + 10])
    return t.tensor(rows)


rec = Tokenizer.from_file(path + "/tokenizer.json")
src = Tokenizer.from_file("/tmp/14/tokenizer.json")
idx = indices(rec, src)
from pools import groups

methods = ["base", "projected", "mean", "intact", "negative", "positive"]
lock = json.loads(Path("../184/lock.json").read_text())


def score(model, r):
    base, donor = model
    lp = (
        base.lm_head(base.model(r[:, :9], use_cache=False).last_hidden_state[:, 6:9])
        .double()
        .log_softmax(-1)
        .flatten(0, 1)
    )
    seq = [encode(rec, src, row[:n]) for row in r.tolist() for n in range(7, 10)]
    valid = t.tensor([bool(q) for q in seq])
    seq = [t.tensor(q or [0]) for q in seq]
    x = t.nn.utils.rnn.pad_sequence(seq, batch_first=True)
    end = t.tensor([len(q) - 1 for q in seq])

    def logits(h=None):
        hook = None
        if h is not None:
            hook = donor.gpt_neox.layers[
                h // 4
            ].attention.dense.register_forward_pre_hook(remove_head(h % 4, end))
        try:
            y = donor.gpt_neox(x, use_cache=False).last_hidden_state[
                t.arange(len(seq)), end
            ]
            return donor.embed_out(y).double().log_softmax(-1)
        finally:
            if hook:
                hook.remove()

    source_lp = logits()
    other, mass = project(lp, source_lp, idx, valid)
    effects = [shift(lp, source_lp, logits(h), idx, valid) for h in cfg["bank"]]
    target = r[:, 7:].flatten()
    cols = []
    paths = [
        z.log_softmax(1)
        for z in [lp, other, *[lp + d for d in effects], *[lp - d for d in effects]]
    ]

    def blend(key):
        return sum(
            w * paths[i].exp() for i, w in zip(groups[key], lock[key], strict=True)
        ).log()

    for z in [
        lp,
        other,
        t.logaddexp(lp, other) - np.log(2),
        blend("intact"),
        blend("negative"),
        blend("positive"),
    ]:
        cols.extend(
            [
                -z.log_softmax(1).gather(1, target[:, None]).reshape(-1, 3),
                (z.argmax(1) == target).reshape(-1, 3),
            ]
        )
    return t.cat(
        [
            *cols,
            valid.reshape(-1, 3),
            mass.reshape(-1, 3),
            t.full((len(r), 1), x.shape[1]),
        ],
        1,
    ).numpy()


@t.no_grad()
def main():
    split = "test"
    names = [
        f"{m}_{s}{i}" for m in methods for s in ["loss", "hit"] for i in range(3)
    ] + ["valid1", "valid2", "valid3", "mass1", "mass2", "mass3", "padded_length"]
    start = time.monotonic()
    t.set_num_threads(3)
    for folder, key in [(path, "tokenizer"), ("/tmp/14", "donor_tokenizer")]:
        assert (
            hashlib.sha256(Path(folder, "tokenizer.json").read_bytes()).hexdigest()
            == cfg[key]
        )
    rows = train()
    assert len(set(map(tuple, rows[:, :7].tolist()))) == 288
    model = [
        (
            cls.from_pretrained(
                folder, attn_implementation="eager", local_files_only=True
            )
            .eval()
            .requires_grad_(False)
        )
        for folder, cls in [(path, LlamaForCausalLM), ("/tmp/14", GPTNeoXForCausalLM)]
    ]
    fingerprint = source["p"]["fingerprint"]
    expected = (
        json.loads(Path("../27/environment.json").read_text())["frozen"][:1]
        + json.loads(Path("../70/environment.json").read_text())["frozen"][:1]
    )
    assert list(map(fingerprint, model)) == expected
    key = hashlib.sha256(
        rows.numpy().tobytes() + str((cfg, expected, t.__version__)).encode()
    )
    for file in (
        __file__,
        "intervention.py",
        "bridge.py",
        "../184/lock.json",
        "pools.py",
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
                shared=idx.shape[1],
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
