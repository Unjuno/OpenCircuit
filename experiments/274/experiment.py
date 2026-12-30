import sys, time, resource, hashlib

sys.path.insert(0, "../268")
from run import models, t
from tables268 import np, json, Path


from design import actions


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
def batch(nets, x, z, root, chunk):
    caches = [m.gpt_neox(x[:, :-1], use_cache=True).past_key_values for m in nets]
    out = []
    indices = [0, 1]
    for a in range(len(z)):
        path = root / f"{chunk}-{a}.npy"
        if path.exists():
            out.append(t.tensor(np.load(path)))
            continue
        tokens = []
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
                tokens.append(b)
        finally:
            for h in handles:
                h.remove()
            for i in indices:
                caches[i].crop(x.shape[1] - 1)
        r = t.cat(tokens, 1)
        np.save(root / "tmp.npy", r.numpy())
        (root / "tmp.npy").replace(path)
        out.append(r)
    return t.cat(out, 1).numpy()


def main():
    start = time.monotonic()
    t.set_num_threads(3)
    nets, fp, expected = models()
    x = np.loadtxt("../268/tables.csv", delimiter=",", dtype=int)[:, :26]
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
        rows.append(batch(nets, b, z, root, i))
        print(i, flush=True)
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
