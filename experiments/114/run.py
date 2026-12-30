import sys
import hashlib, json, resource, runpy, time
from pathlib import Path
import torch as t
import numpy as np
from tokenizers import Tokenizer
from transformers import LlamaForCausalLM
from lists import combine

sys.path.insert(0, "../82")
source = runpy.run_path("../82/run.py")
cfg = source["c"]
path = "/tmp/SmolLM2-135M"


def data():
    tok = Tokenizer.from_file(path + "/tokenizer.json")
    hashes = json.loads(Path("sources.json").read_text())
    rows = []
    for i in cfg["books"][4:]:
        f = Path(f"/tmp/books105/{i}.txt")
        assert hashlib.sha256(f.read_bytes()).hexdigest() == hashes[str(i)]
        text = f.read_text(encoding="utf-8-sig")
        body = (
            text.split("*** START OF", 1)[1].split("\n", 1)[1].split("*** END OF", 1)[0]
        )
        ids = tok.encode(body, add_special_tokens=False).ids
        starts = np.linspace(0.1 * len(ids), 0.9 * len(ids), 16, dtype=int)
        q = (3 * starts[:-1] + 5 * starts[1:]) // 8
        mid = (starts[:-1] + starts[1:]) // 2
        upper = (starts[:-1] + 3 * starts[1:]) // 4
        assert (q >= mid + 23).all() and (q + 23 <= upper).all()
        starts = q
        rows.extend(ids[j : j + 23] for j in starts)
    assert len(set(map(tuple, rows))) == 120
    other = Tokenizer.from_file(path + "-Instruct/tokenizer.json")
    assert tok.get_vocab(False) == other.get_vocab(False)
    return t.tensor(rows)


names = ["base", "instruct", "mix", "alternate", "union", "base_k", "mix_k", "size"]


def score(model, r):
    x = r[:, :22]

    def lp(m):
        return (
            m.lm_head(m.model(x, use_cache=False).last_hidden_state[:, -3:])
            .double()
            .log_softmax(-1)
        )

    u, v = map(lp, model)
    a, b, m = [
        z.topk(8).indices.reshape(-1, 8).tolist() for z in (u, v, t.logaddexp(u, v))
    ]
    out = []
    for i, j, k, ref in zip(a, b, m, r[:, 20:].flatten().tolist()):
        union = combine(i, j)
        out.append(
            [
                ref in z
                for z in (
                    i[:4],
                    j[:4],
                    k[:4],
                    union[:4],
                    union,
                    i[: len(union)],
                    k[: len(union)],
                )
            ]
            + [len(union)]
        )
    return np.array(out, dtype=int)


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
        "lists.py",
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
