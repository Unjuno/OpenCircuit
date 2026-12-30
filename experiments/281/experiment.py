import sys, time, resource, hashlib

sys.path.insert(0, "../268")
from run import models, t
from tables268 import np, json, Path


def actions():
    scale = np.ones((5, 2, 48))
    for i, k in enumerate(["31", "70"]):
        for row, n in [(1, 275), (2, 268)]:
            scale[
                row, i, json.loads(Path(f"../{n}/summary.json").read_text())[k]["heads"]
            ] = 4
        scale[3, i, json.loads(Path("../275/config.yaml").read_text())["draw"][i]] = 4
    scale[4] = 1 + (scale[1] - 1) / 6
    return scale.reshape(5, 2, 6, 8)


def install(m, z):
    def hook(g):
        def change(module, args):
            return (args[0] * g,)

        return change

    return [
        layer.attention.dense.register_forward_pre_hook(
            hook(
                t.tensor(v, dtype=t.float32).repeat_interleave(
                    m.config.hidden_size // 8
                )
            )
        )
        for layer, v in zip(m.gpt_neox.layers, z)
        if (v != 1).any()
    ]


@t.no_grad()
def batch(nets, x, z):
    caches = [m.gpt_neox(x[:, :-1], use_cache=True).past_key_values for m in nets]
    out = []
    for a, indices in [
        (0, [0]),
        (0, [1]),
        (0, [0, 1]),
        (1, [0]),
        (1, [1]),
        (1, [0, 1]),
        (2, [0, 1]),
        (3, [0, 1]),
        (4, [0, 1]),
    ]:
        handles = [h for i in indices for h in install(nets[i], z[a, i])]
        try:
            b = x[:, -1:]
            for j in range(3):
                probs = []
                for i in indices:
                    m = nets[i]
                    state = m.gpt_neox(b, past_key_values=caches[i], use_cache=True)
                    probs.append(
                        m.embed_out(state.last_hidden_state[:, -1]).double().softmax(1)
                    )
                b = sum(probs).argmax(1, keepdim=True)
                out.append(b)
        finally:
            for h in handles:
                h.remove()
            for i in indices:
                caches[i].crop(x.shape[1] - 1)
    return t.cat(out, 1).numpy()


def main():
    start = time.monotonic()
    t.set_num_threads(3)
    nets, fp, expected = models()
    x = np.loadtxt("tables.csv", delimiter=",", dtype=int)[:, :26]
    z = actions()
    key = hashlib.sha256(
        Path(__file__).read_bytes()
        + x.tobytes()
        + z.tobytes()
        + str((expected, t.__version__)).encode()
    ).hexdigest()
    root = Path("/tmp") / key
    root.mkdir(exist_ok=True)
    rows = []
    for i, b in enumerate(t.tensor(x).split(32)):
        f = root / f"{i}.npy"
        if not f.exists():
            np.save(root / "tmp.npy", batch(nets, b, z))
            (root / "tmp.npy").replace(f)
        rows.append(np.load(f))
    assert list(map(fp, nets)) == expected
    np.savetxt("generated.csv", np.vstack(rows), delimiter=",", fmt="%d")
    Path("environment.json").write_text(
        json.dumps(
            dict(
                frozen=expected,
                updated=0,
                seconds=time.monotonic() - start,
                peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
