import json, runpy, time, resource, hashlib
from pathlib import Path
import numpy as np
import torch as t

lib = runpy.run_path("../58/run.py")
p = lib["p"]
c = p["C"]


def metrics(z, r):
    hit = (z.argmax(-1) == r[:, 16:]).all(1)
    nll = -z.log_softmax(-1).gather(-1, r[:, 16:, None]).reshape(-1, 2).mean(1)
    return t.stack([hit.float(), nll], 1).numpy()


def blend(u, v, alpha, temp):
    return (alpha * u + (1 - alpha) * v) / temp


def neighbor(h):
    return h // 4 * 4 + (h + 1) % 4


@t.no_grad()
def main():
    start = time.monotonic()
    t.set_num_threads(4)
    rows = lib["tables"]()
    assert rows.shape == (2048, 18)
    screen, val, test = rows[:128], rows[512:640], rows[1024:]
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
    digest = hashlib.sha256(
        rows.numpy().tobytes() + str((c, hashes, t.__version__)).encode()
    )
    for f in (__file__, "../58/run.py", "../33/run.py"):
        digest.update(Path(f).read_bytes())
    cache = Path("/tmp") / digest.hexdigest()
    cache.mkdir(exist_ok=True)

    def loop(name, x, fn):
        result = []
        for i, r in enumerate(x.split(c["batch"])):
            f = cache / f"{name}_{i}.npy"
            if not f.exists():

                def forward(m, h=-1):
                    return p["forward"](m, r[:, :17], t.full((len(r),), h), False)

                u, v = forward(a), forward(b)
                values = fn(u, v, r, forward)
                np.save(cache / "tmp.npy", values)
                (cache / "tmp.npy").replace(f)
            result.append(np.load(f))
            print(name, i, flush=True)
        return np.concatenate(result)

    grid = [(w, temp) for w in c["alpha"] for temp in c["temp"]]

    def calibrate(u, v, r, forward):
        return np.stack([metrics(blend(u, v, *pair), r) for pair in grid], 1)

    native = loop("grid", screen, calibrate)
    best = int(native[:, :, 1].mean(0).argmin())
    anchor = grid[best]
    candidates = [(h, s) for h in range(24) for s in [-1, 1]]

    def assess(u, v, r, forward):
        z = blend(u, v, *anchor)
        out = []
        for h in range(24):
            delta = c["scale"] * (u - forward(a, h))
            for s in (-1, 1):
                out.append(metrics(z + s * delta, r))
        return np.stack(out, 1)

    scored = loop("screen", screen, assess)
    losses = scored[:, :, 1].mean(0)
    ids = sorted(range(len(candidates)), key=lambda i: (losses[i], candidates[i]))[:3]
    top = [candidates[i] for i in ids]

    def validate(u, v, r, forward):
        z = blend(u, v, *anchor)
        paths = [metrics(z, r)]
        for h, s in top:
            paths.append(metrics(z + s * c["scale"] * (u - forward(a, h)), r))
        return np.stack(paths, 1)

    dev = loop("val", val, validate)
    avg = dev[:, :, 1].mean(0)
    active = int(avg[1:].argmin()) + 1
    use = bool(avg[active] < avg[0])
    head, sign = top[active - 1]
    for name, labels, audit in [
        ("grid", grid, native),
        ("screen", candidates, scored),
        ("validation", [(-1, 0)] + top, dev),
    ]:
        np.savetxt(
            name + ".csv",
            np.column_stack([labels, audit[:, :, 0].sum(0), audit[:, :, 1].mean(0)]),
            delimiter=",",
            header=("alpha,temp" if name == "grid" else "head,sign") + ",hits,nll",
            comments="",
            fmt="%.12g",
        )
    Path("selection.json").write_text(
        json.dumps(
            dict(anchor=anchor, head=head, sign=sign, use=use, neighbor=neighbor(head)),
            indent=2,
        )
    )

    def evaluate(u, v, r, forward):
        z = blend(u, v, *anchor)
        add = lambda h: z + sign * c["scale"] * (u - forward(a, h))
        alt = add(head)
        return np.column_stack(
            [
                metrics(l, r)
                for l in [
                    u,
                    v,
                    (u + v) / 2,
                    z,
                    alt,
                    add(neighbor(head)),
                    alt if use else z,
                ]
            ]
        )

    results = loop("test", test, evaluate)
    assert list(map(p["fingerprint"], [a, b])) == hashes
    cols = [
        v
        for k in ["14m", "31m", "mean", "anchor", "active", "neighbor", "policy"]
        for v in [k, "nll_" + k]
    ]
    np.savetxt(
        "audit.csv",
        results,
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
