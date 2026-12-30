import json, runpy, hashlib, resource, time
from pathlib import Path
import numpy as np
import torch as t

lib = runpy.run_path("../58/run.py")
p = lib["p"]
c = p["C"]


def partition(z):
    return z[:, 0].double().logsumexp(1)


def predict(a, b, z):
    return partition(a) + partition(b) - partition(z) - partition(a + b - z)


def joint(m, x, pair):
    hooks = []
    try:
        for h in pair:
            layer = h // 4
            ids = t.full((len(x),), h)
            mod = m.gpt_neox.layers[layer].attention.dense
            hooks.append(mod.register_forward_hook(p["change"](layer, ids, 4)))
        return p["forward"](m, x, t.full((len(x),), -1), False)
    finally:
        for h in hooks:
            h.remove()


def score(a, b, r, cache, i):
    x = r[:, :17]

    def forward(m, h=-1):
        return p["forward"](m, x, t.full((len(x),), h), False)

    u, v = forward(a), forward(b)
    z = 0.25 * u + 0.75 * v
    first, second = [z + c["scale"] * (u - forward(a, h)) for h in c["pair"]]
    estimate = predict(first, second, z)
    np.save(cache / f"pred{i}.npy", estimate.numpy())
    together = z + c["scale"] * (u - joint(a, x, c["pair"]))
    if i == 0:
        assert t.equal(joint(a, x, c["pair"][:1]), forward(a, c["pair"][0]))
        other = x.clone()
        other[:, 16] = 0

        def changed(model, h=-1):
            return p["forward"](model, other, t.full((len(x),), h), False)

        j = changed(a)
        anchor = 0.25 * j + 0.75 * changed(b)
        paths = [anchor + c["scale"] * (j - changed(a, h)) for h in c["pair"]]
        assert t.equal(estimate, predict(*paths, anchor))
    out = []
    targets = r[:, 16:]
    for logits in [u, v, (u + v) / 2, z, first, second, first + second - z, together]:
        hit = (logits.argmax(-1) == targets).all(1)
        nll = (
            -logits.log_softmax(-1)
            .gather(-1, targets[:, :, None])
            .reshape(-1, 2)
            .mean(1)
        )
        logp = logits[:, 0].gather(1, targets[:, :1]).flatten().double() - partition(
            logits
        )
        out.extend([hit, nll, logp])
    return t.stack(out + [estimate], 1).numpy()


@t.no_grad()
def main():
    start = time.monotonic()
    t.set_num_threads(4)
    rows = lib["tables"]()
    a, b = [
        p["GPTNeoXForCausalLM"]
        .from_pretrained(
            "/tmp/" + name, attn_implementation="eager", local_files_only=True
        )
        .eval()
        .requires_grad_(False)
        for name in ("14", "31")
    ]
    hashes = json.loads(Path("../11/environment.json").read_text())[
        "frozen_before_and_after"
    ]
    assert list(map(p["fingerprint"], [a, b])) == hashes
    key = hashlib.sha256(
        rows.numpy().tobytes() + str((c, hashes, t.__version__)).encode()
    )
    for file in (__file__, "../58/run.py", "../33/run.py"):
        key.update(Path(file).read_bytes())
    cache = Path("/tmp") / key.hexdigest()
    cache.mkdir(exist_ok=True)
    out = []
    for i, r in enumerate(rows.split(c["batch"])):
        f = cache / f"{i}.npy"
        if not f.exists():
            np.save(cache / "tmp.npy", score(a, b, r, cache, i))
            (cache / "tmp.npy").replace(f)
        values = np.load(f)
        assert np.array_equal(values[:, -1], np.load(cache / f"pred{i}.npy"))
        out.append(values)
        print(i, flush=True)
    assert list(map(p["fingerprint"], [a, b])) == hashes
    names = ["14m", "31m", "mean", "anchor", "first", "second", "additive", "joint"]
    cols = [v for k in names for v in (k, "nll_" + k, "logp_" + k)] + ["prediction"]
    np.savetxt(
        "audit.csv",
        np.concatenate(out),
        delimiter=",",
        header=",".join(cols),
        comments="",
        fmt="%.17g",
    )
    Path("environment.json").write_text(
        json.dumps(
            dict(
                seconds=time.monotonic() - start,
                cache=str(cache),
                peak_kib=resource.getrusage(0).ru_maxrss,
                frozen=hashes,
                torch=t.__version__,
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
