import hashlib, json, resource, runpy, time
from pathlib import Path
import numpy as np
import torch as t

lib = runpy.run_path("../62/run.py")
c = lib["c"]
p = lib["p"]


def controls(a, b, z):
    weights = z.double().softmax(1)
    x, y = a.double() - z.double(), b.double() - z.double()
    rms = x.std(1, unbiased=False) * y.std(1, unbiased=False)
    x = x - (x * weights).sum(1, keepdim=True)
    y = y - (y * weights).sum(1, keepdim=True)
    norm = ((weights * x * x).sum(1) * (weights * y * y).sum(1)).sqrt()
    cov = (weights * x * y).sum(1).abs()
    return t.stack([rms, norm, cov], 1)


def score(a, b, r, folder, i):
    x = r[:, :17]

    def forward(m, h=-1):
        return p["forward"](m, x, t.full((len(x),), h), False)

    u, v = forward(a), forward(b)
    z = 0.25 * u + 0.75 * v
    first, second = [z + c["scale"] * (u - forward(a, h)) for h in c["pair"]]
    norm = controls(first[:, 0], second[:, 0], z[:, 0])[:, 1].numpy()
    high = np.argsort(-norm.reshape(-1, 16), axis=1, kind="stable").argsort(1) < 4
    forecasts = np.column_stack([norm, high.flatten()])
    np.save(folder / f"pred{i}.npy", forecasts)
    delta = c["scale"] * (u - lib["joint"](a, x, c["pair"]))
    z = z.double()
    plus = z + delta.double()
    minus = z - delta.double()
    target = r[:, 16:17]

    def logp(out):
        return out[:, 0].gather(1, target).flatten() - lib["partition"](out)

    def hit(out):
        return (out.argmax(-1) == r[:, 16:]).all(1)

    penalty = (lib["partition"](plus) + lib["partition"](minus)) / 2 - lib["partition"](
        z
    )
    return t.column_stack(
        [
            hit(z),
            hit(plus),
            hit(minus),
            logp(z),
            logp(plus),
            logp(minus),
            penalty,
            t.from_numpy(forecasts),
        ]
    ).numpy()


@t.no_grad()
def main():
    start = time.monotonic()
    t.set_num_threads(4)
    rows = lib["lib"]["tables"]().reshape(2, 512, 18)[:, :256].reshape(512, 18)
    models = [
        p["GPTNeoXForCausalLM"]
        .from_pretrained(
            "/tmp/" + k, attn_implementation="eager", local_files_only=True
        )
        .eval()
        .requires_grad_(False)
        for k in ("14", "31")
    ]
    hashes = json.loads(Path("../11/environment.json").read_text())[
        "frozen_before_and_after"
    ]
    assert list(map(p["fingerprint"], models)) == hashes
    key = hashlib.sha256(
        rows.numpy().tobytes() + str((c, hashes, t.__version__)).encode()
    )
    for src in [__file__, "../62/run.py", "../58/run.py", "../33/run.py"]:
        key.update(Path(src).read_bytes())
    cache = Path("/tmp") / key.hexdigest()
    out = []
    for j, pair in enumerate(c["pairs"]):
        c["pair"] = pair
        folder = cache / str(j)
        folder.mkdir(parents=True, exist_ok=True)
        for i, r in enumerate(rows.split(c["batch"])):
            f = folder / f"{i}.npy"
            if not f.exists():
                values = score(*models, r, folder, i)
                np.save(folder / "tmp.npy", values)
                (folder / "tmp.npy").replace(f)
            a = np.load(f)
            assert np.array_equal(a[:, -2:], np.load(folder / f"pred{i}.npy"))
            out.append(a)
            print(j, i, flush=True)
    assert list(map(p["fingerprint"], models)) == hashes
    np.savetxt(
        "audit.csv",
        np.concatenate(out),
        delimiter=",",
        header="anchor,plus,minus,anchor_logp,plus_logp,minus_logp,penalty,weighted,high",
        comments="",
        fmt="%.17g",
    )
    Path("environment.json").write_text(
        json.dumps(
            dict(
                frozen=hashes,
                seconds=time.monotonic() - start,
                cache=str(cache),
                peak_kib=resource.getrusage(0).ru_maxrss,
                torch=t.__version__,
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
