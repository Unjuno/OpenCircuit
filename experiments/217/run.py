import time, resource, sys, json, runpy, hashlib
from pathlib import Path
import torch as t
import numpy as np
from transformers import GPTNeoXForCausalLM

sys.path.insert(0, "../212")
from slice_head import PromptHead
from intervention import remove_head


def adjust(h, factor):
    def hook(module, args):
        y = args[0].clone()
        y[:, -1, h * 32 : (h + 1) * 32] *= factor
        return (y,)

    return hook


def generate(m, heads, policies, x):
    features = []
    for h, p in zip(heads, policies):
        logit = h(x).double() @ t.tensor(p["weights"], dtype=t.double) + p["bias"]
        features.append(logit.sigmoid())

    def step():
        state = m.gpt_neox(x, use_cache=False).last_hidden_state[:, -1]
        return m.embed_out(state).double().log_softmax(1)

    def describe(lp):
        top = lp.topk(2).values
        features.extend([top[:, 0], top[:, 0] - top[:, 1], -(lp.exp() * lp).sum(1)])

    for _ in range(2):
        lp = step()
        describe(lp)
        x = t.column_stack([x, lp.argmax(1)])
    a = step()
    hook = m.gpt_neox.layers[1].attention.dense.register_forward_pre_hook(
        remove_head(2)
    )
    try:
        b = step()
    finally:
        hook.remove()
    l, h, factor = json.loads(Path("../216/summary.json").read_text())["selected"]
    handle = m.gpt_neox.layers[l].attention.dense.register_forward_pre_hook(
        adjust(h, factor)
    )
    try:
        single = step().argmax(1)
        other = m.gpt_neox.layers[1].attention.dense.register_forward_pre_hook(
            remove_head(2)
        )
        try:
            pair = step().argmax(1)
        finally:
            other.remove()
    finally:
        handle.remove()
    for lp in [a, b]:
        describe(lp)
    i, j = a.argmax(1), b.argmax(1)
    k = t.arange(len(x))
    features.extend(
        [
            i != j,
            a[k, i] - a[k, j],
            b[k, j] - b[k, i],
            (a.exp() - b.exp()).abs().sum(1) / 2,
        ]
    )
    return t.column_stack([x[:, -2:], i, j, *features, single, pair])


@t.no_grad()
def main():
    start = time.monotonic()
    t.set_num_threads(3)
    s = runpy.run_path("../207/run.py")
    nets = [
        GPTNeoXForCausalLM.from_pretrained(
            f"/tmp/{i}", attn_implementation="eager", local_files_only=True
        )
        .eval()
        .requires_grad_(False)
        for i in [14, 70]
    ]
    fingerprint = s["source"]["p"]["fingerprint"]
    expected = json.loads(Path("../70/environment.json").read_text())["frozen"][::2]
    assert list(map(fingerprint, nets)) == expected
    heads = [PromptHead(m.gpt_neox, s["alphabet"]()).eval() for m in nets]
    assert json.loads(Path("../211/lock.json").read_text())["advance"]
    assert json.loads(Path("../216/summary.json").read_text())["advance"]
    splits = ["pair_test"]
    for split in splits:
        rows = s["train"](split)
        key = hashlib.sha256(
            rows.numpy().tobytes() + str((expected, t.__version__)).encode()
        )
        for file in [
            __file__,
            "descriptor.py",
            "slice_head.py",
            "intervention.py",
            "../206/summary.json",
            "../216/summary.json",
            "../207/run.py",
        ]:
            key.update(
                (
                    Path(file) if Path(file).exists() else Path("../212") / file
                ).read_bytes()
            )
        cache = Path("/tmp") / key.hexdigest()
        cache.mkdir(exist_ok=True)
        out = []
        for i, r in enumerate(rows.split(24)):
            f = cache / f"{i}.npy"
            if not f.exists():
                pred = generate(nets[0], heads, s["policies"], r[:, :36].clone())
                np.save(cache / "tmp.npy", t.column_stack([r[:, 36:], pred]).numpy())
                (cache / "tmp.npy").replace(f)
            out.append(np.load(f))
        np.savetxt(split + ".csv", np.vstack(out), delimiter=",", fmt="%.12g")
        print(split, cache, flush=True)
    assert list(map(fingerprint, nets)) == expected
    Path("environment.json").write_text(
        json.dumps(
            dict(
                seconds=time.monotonic() - start,
                peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                frozen=expected,
                updated=0,
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
