import sys
import hashlib, json, resource, runpy, time
from pathlib import Path
import torch as t
import numpy as np
from tokenizers import Tokenizer
from descriptor import describe

from intervention import remove_head
from dates import tables
from formats import render
from transformers import GPTNeoXForCausalLM

sys.path.insert(0, "../82")
source = runpy.run_path("../82/run.py")
cfg = source["c"]
path = "/tmp/SmolLM2-135M"


methods = ["donor", "mask5", "mask6", "mask7"]


def train(split):
    a, b = [Tokenizer.from_file(f"/tmp/{i}/tokenizer.json") for i in [14, 70]]
    assert a.get_vocab(False) == b.get_vocab(False)
    rows = []
    for q, answer in (
        render(*row, k)
        for group in tables(cfg)[split]
        for k in range(4)
        for row in group
    ):
        ids = a.encode(q + answer, add_special_tokens=False).ids
        assert ids == b.encode(q + answer, add_special_tokens=False).ids
        assert ids[:-3] == a.encode(q, add_special_tokens=False).ids
        assert a.decode(ids[-3:]) == answer
        rows.append(ids)
    return t.tensor(rows)


lock = json.loads(Path("../201/lock.json").read_text())
assert lock["selected"] == "14M"


def prefill(m, prompt, key):
    o = m.gpt_neox(prompt, use_cache=False, output_attentions=True)
    f = t.cat([describe(a) for a in o.attentions], 1).double()
    p = lock["models"][key]
    raw = f[:, p["indices"]] @ t.tensor(p["weights"], dtype=t.double) + p["bias"]
    logits = m.embed_out(o.last_hidden_state[:, -1]).double()
    return logits, raw, raw >= np.log(9.0)


def step(m, x):
    return m.embed_out(m.gpt_neox(x, use_cache=False).last_hidden_state[:, -1]).double()


def score(model, r):
    a = model[0]
    prompt = r[:, :36].clone()
    u, p, take = prefill(a, prompt, "14M")
    if r.shape[1] == 36:
        return p[:, None].numpy()
    x = t.column_stack([prompt, u.argmax(1)])
    x = t.column_stack([x, step(a, x).argmax(1)])
    intact = step(a, x).argmax(1)
    hook = a.gpt_neox.layers[1].attention.dense.register_forward_pre_hook(
        remove_head(2)
    )
    try:
        masked = step(a, x).argmax(1)
    finally:
        hook.remove()
    return t.column_stack([r[:, 36:39], x[:, -2:], intact, masked, p, take]).numpy()


@t.no_grad()
def main():
    split = sys.argv[1]
    assert split in ("adapt", "confirm")
    if split == "confirm":
        assert Path("offsets.json").is_file()
    names = [
        "target_day",
        "target_slash",
        "target_month",
        "day",
        "slash",
        "base",
        "masked",
        "score",
        "decision",
    ]
    start = time.monotonic()
    t.set_num_threads(3)
    rows = train(split)
    assert rows.shape == (16 * cfg["counts"][split], 39)
    if split == "adapt":
        rows = rows[:, :36].clone()
        names = ["raw"]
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
        "original.py",
        "../201/lock.json",
        "descriptor.py",
        "formats.py",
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
