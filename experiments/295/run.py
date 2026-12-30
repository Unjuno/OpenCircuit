import sys, time, resource
from experiment import models, install, actions, t, np, Path, json


def events():
    y = np.loadtxt("../293/tables.csv", delimiter=",", dtype=int)[:, 12:]
    p = np.loadtxt("../293/generated.csv", delimiter=",", dtype=int).reshape(
        len(y), 10, 4
    )
    h = (p == y[:, None]).all(2)
    a, b = h[:, 8], h[:, 5]
    return np.column_stack([b & ~a, a & ~b]).astype(float)


@t.no_grad()
def encode(nets, x):
    states = []
    for m in nets:
        h = t.cat(
            [
                m.gpt_neox(b, use_cache=False).last_hidden_state[:, -1].double()
                for b in x.split(40)
            ]
        )
        states.append(t.nn.functional.normalize(h))
    return t.cat(states, 1).numpy() / np.sqrt(3)


@t.no_grad()
def generate(nets, b, ids):
    z = actions()
    handles = []
    try:
        for i in ids:
            width = nets[i].config.num_attention_heads
            handles.extend(install(nets[i], z[i, : 6 * width].reshape(6, width)))
        # Prefill must be unscaled, so use caches obtained outside this block.
        return rollout(nets, b, ids)
    finally:
        for h in handles:
            h.remove()


def rollout(nets, b, ids):
    token, cache = b
    out = []
    for _ in range(4):
        probs = []
        for i in ids:
            m = nets[i]
            h = m.gpt_neox(token, past_key_values=cache[i], use_cache=True)
            probs.append(m.embed_out(h.last_hidden_state[:, -1]).double().softmax(1))
        token = sum(probs).argmax(1, keepdim=True)
        out.append(token)
    return t.cat(out, 1)


@t.no_grad()
def main():
    start = time.monotonic()
    t.set_num_threads(3)
    nets, fp, expected = models()
    data = lambda f: t.tensor(
        np.loadtxt(f, delimiter=",", dtype=int, usecols=range(12))
    )
    x = data("tables.csv")
    mode = sys.argv[1]
    if mode == "fit":
        f = encode(nets, data("../293/tables.csv"))
        g = encode(nets, x)
        k = f @ f.T
        np.testing.assert_allclose(
            k, np.loadtxt("../294/kernel.csv", delimiter=","), atol=1e-8
        )
        target = events()
        means = target.mean(0)
        beta = np.linalg.solve(k + 0.3 * np.eye(len(k)), target - means)
        scores = np.clip(g @ (f.T @ beta) + means, 0, 1)
        np.savetxt("scores.csv", scores, delimiter=",", fmt="%.9f")
        np.savetxt("cross.csv", g @ f.T, delimiter=",", fmt="%.12f")
    else:
        assert mode == "chosen"
        scores = np.loadtxt("scores.csv", delimiter=",")
        switch = scores[:, 0] > scores[:, 1]
        out = t.empty((len(x), 4), dtype=t.long)
        for mask, ids in [(switch, [0]), (~switch, [1, 2])]:
            for idx in t.tensor(np.flatnonzero(mask)).split(32):
                if len(idx) == 0:
                    continue
                cache = {
                    i: nets[i].gpt_neox(x[idx, :11], use_cache=True).past_key_values
                    for i in ids
                }
                out[idx] = generate(nets, (x[idx, 11:], cache), ids)
        np.savetxt("chosen.csv", out.numpy(), delimiter=",", fmt="%d")
    assert list(map(fp, nets)) == expected
    Path(mode + "_environment.json").write_text(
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
