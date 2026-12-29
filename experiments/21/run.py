import sys, json, time, resource
from pathlib import Path
import torch as t
import numpy as np

sys.path.insert(0, "../11")
import run as p


from tables import data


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


def score(models, x, bias, prior, shuffled):
    u, v = [
        m.embed_out(m.gpt_neox(x, use_cache=False).last_hidden_state[:, -2:])
        for m in models
    ]
    mean = (u + v) * 0.5
    return t.stack(
        [
            l.argmax(-1)
            for l in (
                u,
                v,
                mean,
                0.25 * u + 0.75 * v,
                0.75 * u + 0.25 * v,
                mean + 0.25 * prior,
                mean + 0.25 * shuffled,
                mean + 0.25 * bias,
            )
        ],
        1,
    )


@t.no_grad()
def main():
    start = time.monotonic()
    t.set_num_threads(4)
    old = data(20)
    new = data()[512:]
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
    shuffled = bias[
        :, t.randperm(bias.size(1), generator=t.Generator().manual_seed(21))
    ]
    cache = Path("/tmp") / p.digest(
        Path(__file__).read_bytes()
        + rows.numpy().tobytes()
        + str((hashes, t.__version__)).encode()
    )
    cache.mkdir(exist_ok=True)
    hits = []
    for i, r in enumerate(rows[512:].split(32)):
        f = cache / f"{i}.npy"
        if not f.exists():
            pred = score(models, r[:, :18], bias, prior, shuffled)
            np.save(cache / "tmp.npy", (pred == r[:, None, 17:]).all(2).numpy())
            (cache / "tmp.npy").replace(f)
        hits.append(np.load(f))
        print(i, flush=True)
    assert hashes == list(map(p.fingerprint, models))
    names = ["14m", "31m", "mean", "heavy31", "heavy14", "prior", "shuffled", "mlp"]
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
