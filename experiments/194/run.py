import sys
import hashlib, json, resource, runpy, time
from pathlib import Path
import torch as t
import numpy as np
from tokenizers import Tokenizer
from transformers import LlamaForCausalLM
from intervention import remove_head
from design import dates
from transformers import GPTNeoXForCausalLM

sys.path.insert(0, "../82")
source = runpy.run_path("../82/run.py")
cfg = source["c"]
path = "/tmp/SmolLM2-135M"


methods = [
    "base",
    "donor",
    *[f"{m}{h}" for h in cfg["bank"] for m in ["masked", "plus", "minus"]],
]


def train():
    a, b = [Tokenizer.from_file(f"/tmp/{i}/tokenizer.json") for i in [14, 70]]
    assert a.get_vocab(False) == b.get_vocab(False)
    rows = []
    for q, answer in list(dates(cfg["seed"]))[4::6]:
        ids = a.encode(q + answer, add_special_tokens=False).ids
        assert ids == b.encode(q + answer, add_special_tokens=False).ids
        assert ids[:-3] == a.encode(q, add_special_tokens=False).ids
        assert a.decode(ids[-3:]) == answer
        distractor = [
            line[-2:]
            for line in q.splitlines()[:-1]
            if line.split("=> ")[1][:2] == answer[1:3]
        ]
        assert len(distractor) == 1 and distractor[0] != answer[-2:]
        rows.append(ids + [a.token_to_id(distractor[0])])
    return t.tensor(rows)


def score(model, r):
    def logits(m):
        return m.embed_out(
            m.gpt_neox(r[:, :38], use_cache=False).last_hidden_state[:, -1]
        ).double()

    donor, base = model
    u, v = logits(donor), logits(base)

    def stats(z):
        lp = z.log_softmax(-1)
        pred = z.argmax(1)
        return t.stack(
            [*lp.gather(1, r[:, 38:40]).T, pred == r[:, 38], pred == r[:, 39], pred], 1
        )

    cols = [stats(v), stats(u)]
    for h in cfg["bank"]:
        handle = donor.gpt_neox.layers[
            h // 4
        ].attention.dense.register_forward_pre_hook(remove_head(h % 4))
        try:
            masked = logits(donor)
        finally:
            handle.remove()
        d = cfg["scale"] * (u - masked)
        cols.extend([stats(masked), stats(v + d), stats(v - d)])
    return t.cat(cols, 1).numpy()


@t.no_grad()
def main():
    split = "train"
    names = [
        f"{m}_{s}"
        for m in methods
        for s in ["target", "distractor", "correct", "copied", "argmax"]
    ]
    start = time.monotonic()
    t.set_num_threads(3)
    rows = train()
    assert rows.shape == (120, 40), rows.shape
    model = [
        GPTNeoXForCausalLM.from_pretrained(
            f"/tmp/{i}", attn_implementation="eager", local_files_only=True
        )
        .eval()
        .requires_grad_(False)
        for i in [14, 70]
    ]
    fingerprint = source["p"]["fingerprint"]
    expected = json.loads(Path("../70/environment.json").read_text())["frozen"][::2]
    assert list(map(fingerprint, model)) == expected
    key = hashlib.sha256(
        rows.numpy().tobytes() + str((cfg, expected, t.__version__)).encode()
    )
    for file in (
        __file__,
        "intervention.py",
        "design.py",
        "original.py",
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
