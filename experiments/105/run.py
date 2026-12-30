import sys
import hashlib, json, resource, runpy, time
from pathlib import Path
import torch as t
import numpy as np
from tokenizers import Tokenizer
from transformers import LlamaForCausalLM
from intervention import mask

sys.path.insert(0, "../82")
source = runpy.run_path("../82/run.py")
cfg = source["c"]
path = "/tmp/SmolLM2-135M"


def data(screen):
    tok = Tokenizer.from_file(path + "/tokenizer.json")
    hashes = json.loads(Path("sources.json").read_text())
    rows = []
    for i in cfg["books"][:4] if screen else cfg["books"][4:]:
        f = Path(f"/tmp/books105/{i}.txt")
        assert hashlib.sha256(f.read_bytes()).hexdigest() == hashes[str(i)]
        text = f.read_text(encoding="utf-8-sig")
        body = (
            text.split("*** START OF", 1)[1].split("\n", 1)[1].split("*** END OF", 1)[0]
        )
        ids = tok.encode(body, add_special_tokens=False).ids
        starts = np.linspace(
            0.1 * len(ids), 0.9 * len(ids), 8 if screen else 16, dtype=int
        )
        assert starts[-1] + 23 < len(ids) and np.diff(starts).min() >= 23
        rows.extend(ids[j : j + 23] for j in starts)
    assert len(set(map(tuple, rows))) == (32 if screen else 128)
    other = Tokenizer.from_file(path + "-Instruct/tokenizer.json")
    assert tok.get_vocab(False) == other.get_vocab(False)
    return t.tensor(rows)


def logits(m, x, head=None):
    handle = None
    if head is not None:
        handle = m.model.layers[head // 9].self_attn.o_proj.register_forward_pre_hook(
            mask(head)
        )
    try:
        return m.lm_head(m.model(x, use_cache=False).last_hidden_state[:, -3:])
    finally:
        if handle is not None:
            handle.remove()


names = ["base", "instruct", "mean", "mix", "self", "adj", "transfer"]


def score(model, r, head):
    base, inst = model
    x = r[:, :22]
    ref = r[:, 20:]
    u, v = logits(base, x), logits(inst, x)

    def transfer(h):
        return u + cfg["scale"] * (v - logits(inst, x, h))

    if head == "screen":
        return t.stack(
            [
                z.log_softmax(-1)
                .gather(2, ref.unsqueeze(2))
                .mean((1, 2), dtype=t.float64)
                for z in [u] + [transfer(h) for h in cfg["bank"]]
            ],
            1,
        ).numpy()
    self_path = u if head is None else u + cfg["scale"] * (u - logits(base, x, head))
    selected = u if head is None else transfer(head)
    paths = [
        z.log_softmax(-1).double()
        for z in (u, v, (u + v) / 2, self_path, transfer(cfg["control"]), selected)
    ]
    paths.insert(3, t.logaddexp(*paths[:2]) - np.log(2))
    out = []
    for lp in paths:
        out.extend(
            [lp.gather(2, ref.unsqueeze(2)).squeeze(2), (lp.argmax(2) == ref).all(1)]
        )
    return t.column_stack(out).numpy()


@t.no_grad()
def main():
    start = time.monotonic()
    t.set_num_threads(3)
    screen = "--screen" in sys.argv
    head = (
        "screen" if screen else json.loads(Path("selection.json").read_text())["head"]
    )
    rows = data(screen)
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
        rows.numpy().tobytes() + str((head, cfg, expected, t.__version__)).encode()
    )
    for file in (
        __file__,
        "intervention.py",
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
            np.save(cache / "tmp.npy", score(model, r, head))
            (cache / "tmp.npy").replace(f)
        out.append(np.load(f))
        print(i, flush=True)
    assert list(map(fingerprint, model)) == expected
    if screen:
        scores = np.concatenate(out)
        np.savetxt("screen.csv", scores, delimiter=",", fmt="%.17g")
        from selection import select

        chosen = select(scores, cfg["bank"])
        Path("selection.json").write_text(
            json.dumps(
                dict(
                    head=chosen,
                    seconds=time.monotonic() - start,
                    frozen=expected,
                    peak_kib=resource.getrusage(0).ru_maxrss,
                ),
                indent=2,
            )
        )
        print(chosen)
        return
    np.savetxt(
        "audit.csv",
        np.concatenate(out),
        fmt="%.17g",
        delimiter=",",
        header=",".join(k + j for k in names for j in ("1", "2", "3", "hit")),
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
