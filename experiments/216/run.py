import sys, json, time, resource, runpy, hashlib
from pathlib import Path
import torch as t
import numpy as np
from transformers import GPTNeoXForCausalLM

sys.path.insert(0, "../211")


def scale(h, s):
    def hook(module, args):
        y = args[0].clone()
        y[:, -1, h * 32 : (h + 1) * 32] *= s
        return (y,)

    return hook


def candidates():
    return [(0, 0, 1), (1, 2, 0)] + [
        (l, h, s)
        for l in range(6)
        for h in range(4)
        if (l, h) != (1, 2)
        for s in (-1, 0, 2)
    ]


def predict(m, x, choices):
    cache = m.gpt_neox(x[:, :-1], use_cache=True).past_key_values
    out = []
    for l, h, s in choices:
        extra = (
            m.gpt_neox.layers[1].attention.dense.register_forward_pre_hook(scale(2, 0))
            if s != 1
            else None
        )
        hook = m.gpt_neox.layers[l].attention.dense.register_forward_pre_hook(
            scale(h, s)
        )
        try:
            z = m.gpt_neox(x[:, -1:], past_key_values=cache, use_cache=True)
            out.append(m.embed_out(z.last_hidden_state[:, 0]).argmax(1))
            cache.crop(x.shape[1] - 1)
        finally:
            hook.remove()
            if extra is not None:
                extra.remove()
    return t.stack(out, 1)


@t.no_grad()
def main():
    start = time.monotonic()
    t.set_num_threads(3)
    src = runpy.run_path("../207/run.py")
    rows = src["train"]("event_train")
    old = np.loadtxt("../211/event_train.csv", delimiter=",")
    np.testing.assert_array_equal(old[:, :3], rows[:, 36:])
    x = t.column_stack([rows[:, :36], t.tensor(old[:, 3:5], dtype=t.long)])
    m = (
        GPTNeoXForCausalLM.from_pretrained(
            "/tmp/14", attn_implementation="eager", local_files_only=True
        )
        .eval()
        .requires_grad_(False)
    )
    fp = src["source"]["p"]["fingerprint"]
    sha = fp(m)
    assert sha == json.loads(Path("../211/environment.json").read_text())["frozen"][0]
    cache = (
        Path("/tmp")
        / hashlib.sha256(
            Path(__file__).read_bytes()
            + x.numpy().tobytes()
            + sha.encode()
            + t.__version__.encode()
        ).hexdigest()
    )
    cache.mkdir(exist_ok=True)
    out = []
    for i, b in enumerate(x.split(64)):
        p = cache / f"{i}.npy"
        if not p.exists():
            np.save(cache / "tmp.npy", predict(m, b, candidates()).numpy())
            (cache / "tmp.npy").replace(p)
        out.append(np.load(p))
        print(i, flush=True)
    assert fp(m) == sha
    np.savetxt("months.csv", np.vstack(out), delimiter=",", fmt="%d")
    Path("environment.json").write_text(
        json.dumps(
            dict(
                seconds=time.monotonic() - start,
                peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                frozen=sha,
                updated=0,
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
