import sys, json, time, resource
from pathlib import Path
import torch as t
import numpy as np

sys.path.insert(0, "../11")
import run as p


from tables import data, crossed


def capture(k):
    def hook(module, args, out):
        if args[0].ndim == 3:
            state[k] = (out if t.is_tensor(out) else out[0])[:, -2:]
            state[k + "in"] = args[0][:, -2:]

    return hook


state = {}


def effects(m, x):
    h = m.gpt_neox(x, use_cache=False).last_hidden_state[:, -2:]
    l = m.embed_out(h)

    def erase(k):
        return m.embed_out(m.gpt_neox.final_layer_norm(state["nin"] - state[k]))

    return l, [l - erase(k) for k in "am"]


def score(models, x, bias, prior):
    h = [m.gpt_neox(x, use_cache=False).last_hidden_state[:, -2:] for m in models]
    u, v = [m.embed_out(z) for m, z in zip(models, h)]
    mean = (u + v) * 0.5
    return t.cat([z[:, 0] for z in h], 1), t.stack(
        [
            l.argmax(-1)
            for l in (
                u,
                v,
                mean,
                u + 0.25 * prior,
                v + 0.25 * prior,
                mean + 0.25 * bias,
                mean + 0.25 * prior,
            )
        ],
        1,
    )


@t.no_grad()
def main():
    start = time.monotonic()
    t.set_num_threads(4)
    old = data(20)
    new = crossed()
    assert not set(map(tuple, old[:, :15])) & set(map(tuple, new[:, :15]))
    rows = t.tensor(np.concatenate([old[:512], new]))
    models = [
        p.GPTNeoXForCausalLM.from_pretrained(
            "/tmp/" + m, attn_implementation="eager", local_files_only=True
        )
        .eval()
        .requires_grad_(False)
        for m in ("14", "31")
    ]
    hashes = list(map(p.fingerprint, models))
    assert (
        hashes == json.load(open("../11/environment.json"))["frozen_before_and_after"]
    )
    for m in models:
        l = m.gpt_neox.layers[-1]
        for name, module in [
            ("a", l.attention),
            ("m", l.mlp),
            ("n", m.gpt_neox.final_layer_norm),
        ]:
            module.register_forward_hook(capture(name))
    biases = []
    priors = []
    for r in rows[:512, :18].split(32):
        v, d = effects(models[1], r)
        biases.append(d[1])
        priors.append(v)
    bias = t.cat(biases).mean(0)
    prior = -t.cat(priors).mean(0)
    prior -= prior.mean(1, keepdim=True)
    prior *= bias.std(1, keepdim=True) / prior.std(1, keepdim=True)
    cache = Path("/tmp") / p.digest(
        Path(__file__).read_bytes()
        + rows.numpy().tobytes()
        + str((hashes, t.__version__)).encode()
    )
    cache.mkdir(exist_ok=True)
    hits = []
    features = []
    for i, r in enumerate(rows[512:].split(32)):
        f = cache / f"{i}.npz"
        if not f.exists():
            feat, pred = score(models, r[:, :18], bias, prior)
            if i == 0:
                altered = r[:, :18].clone()
                altered[:, 17] = 0
                assert t.equal(feat, score(models, altered, bias, prior)[0])
            np.savez(
                cache / "tmp.npz",
                hit=(pred == r[:, None, 17:]).all(2).numpy(),
                feat=feat.numpy(),
            )
            (cache / "tmp.npz").replace(f)
        with np.load(f) as z:
            hits.append(z["hit"])
            features.append(z["feat"])
        print(i, flush=True)
    assert hashes == list(map(p.fingerprint, models))
    np.savez("states.npz", x=np.concatenate(features))
    names = ["14m", "31m", "mean", "prior14", "prior31", "mlp", "prior"]
    np.savetxt(
        "audit.csv",
        np.concatenate(hits),
        fmt="%d",
        delimiter=",",
        header=",".join(names),
        comments="",
    )
    Path("environment.json").write_text(
        json.dumps(
            dict(
                seconds=time.monotonic() - start,
                peak_kib=resource.getrusage(0).ru_maxrss,
                frozen=hashes,
                cache=str(cache),
                torch=t.__version__,
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
