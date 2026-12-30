import sys
import hashlib, json, resource, runpy, time
from pathlib import Path
import torch as t
import numpy as np
from tokenizers import Tokenizer
from transformers import LlamaForCausalLM
from intervention import remove_head
from dates import dates
from transformers import GPTNeoXForCausalLM

sys.path.insert(0, "../82")
source = runpy.run_path("../82/run.py")
cfg = source["c"]
path = "/tmp/SmolLM2-135M"


methods = ["donor", "mask5", "mask6", "mask7"]


def train():
    a, b = [Tokenizer.from_file(f"/tmp/{i}/tokenizer.json") for i in [14, 70]]
    assert a.get_vocab(False) == b.get_vocab(False)
    rows = []
    for q, answer in dates(cfg["seed"]):
        ids = a.encode(q + answer, add_special_tokens=False).ids
        assert ids == b.encode(q + answer, add_special_tokens=False).ids
        assert ids[:-3] == a.encode(q, add_special_tokens=False).ids
        assert a.decode(ids[-3:]) == answer
        rows.append(ids)
    return t.tensor(rows)


def generate(model, x):
    def step(tokens):
        h = model.gpt_neox(tokens, use_cache=False).last_hidden_state[:, -1]
        return model.embed_out(h).argmax(1)

    for _ in range(38 - x.shape[1]):
        x = t.cat([x, step(x)[:, None]], 1)
    outputs = [step(x)]
    for h in cfg["bank"]:
        handle = model.gpt_neox.layers[
            h // 4
        ].attention.dense.register_forward_pre_hook(remove_head(h % 4))
        try:
            outputs.append(step(x))
        finally:
            handle.remove()
    return t.column_stack([x[:, -2:], *outputs])


def score(model, r):
    pred = generate(model[0], r[:, :36].clone())
    return t.cat(
        [pred, r[:, 36:], generate(model[0], r[:, :38].clone())[:, 2:]], 1
    ).numpy()


@t.no_grad()
def main():
    split = "test"
    names = [
        "day",
        "separator",
        *methods,
        "target_day",
        "target_separator",
        "target_month",
    ]
    names.extend(["forced_" + m for m in methods])
    start = time.monotonic()
    t.set_num_threads(3)
    rows = train()
    assert rows.shape == (1440, 39), rows.shape
    model = [
        GPTNeoXForCausalLM.from_pretrained(
            f"/tmp/{i}", attn_implementation="eager", local_files_only=True
        )
        .eval()
        .requires_grad_(False)
        for i in [14]
    ]
    fingerprint = source["p"]["fingerprint"]
    expected = json.loads(Path("../70/environment.json").read_text())["frozen"][:1]
    assert list(map(fingerprint, model)) == expected
    key = hashlib.sha256(
        rows.numpy().tobytes() + str((cfg, expected, t.__version__)).encode()
    )
    for file in (
        __file__,
        "intervention.py",
        "dates.py",
        "../194/lock.json",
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
