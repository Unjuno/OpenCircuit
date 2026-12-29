import sys, json, time, resource
from pathlib import Path
import torch as t
import numpy as np

sys.path.insert(0, "../11")
import run as p


def data():
    tok = p.Tokenizer.from_file("/tmp/14/tokenizer.json")
    seen = set()
    rows = []
    for book, n in [(1400, 512), (1260, 1024), (345, 512), (76, 1024)]:
        ids = tok.encode(
            " ".join(
                " ".join(
                    Path(f"/tmp/{book}.txt").read_text().splitlines()[500:]
                ).split()
            )
        ).ids
        count = 0
        for i in range(0, len(ids) - 17, 18):
            key = tuple(ids[i : i + 16])
            if key in seen:
                continue
            seen.add(key)
            rows.append(ids[i : i + 18])
            count += 1
            if count == n:
                break
        assert count == n
    return t.tensor(rows)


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


def score(models, x, other):
    (u, a), (v, b) = [effects(m, x) for m in models]
    noise = [e for m in models for e in effects(m, other)[1]]
    base = (u + v) * 0.5
    out = []
    features = []
    ref = base[:, 0].log_softmax(-1)
    best = ref.argmax(1, keepdim=True)

    def add(l):
        out.append(l.argmax(-1))
        lp = l[:, 0].log_softmax(-1)
        top = lp.topk(2).values
        idx = lp.argmax(1, keepdim=True)
        features.append(
            t.stack(
                [
                    top[:, 0],
                    top[:, 0] - top[:, 1],
                    (idx == best).float().flatten(),
                    (lp - ref).gather(1, best).flatten(),
                    (lp - ref).gather(1, idx).flatten(),
                ],
                1,
            )
        )

    for l in (u, v, base):
        add(l)
    for d in a + b + [u - base, v - base] + noise:
        add(base + 0.25 * d)
    return t.stack(out, 1), t.stack(features, 1)


@t.no_grad()
def main():
    start = time.monotonic()
    t.set_num_threads(4)
    rows = data()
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
    noise = rows[t.randint(512, (2560,), generator=t.Generator().manual_seed(15)), :17]
    cache = Path("/tmp") / p.digest(
        Path(__file__).read_bytes()
        + rows.numpy().tobytes()
        + str((hashes, t.__version__)).encode()
    )
    cache.mkdir(exist_ok=True)
    hits = []
    feats = []
    for i, r in enumerate(rows[512:].split(32)):
        f = cache / f"{i}.npz"
        if not f.exists():
            pred, feat = score(models, r[:, :17], noise[i * 32 : i * 32 + 32])
            if i == 0:
                changed = r[:, :17].clone()
                changed[:, 16] = 0
                _, alt = score(models, changed, noise[:32])
                assert t.equal(alt, feat)
            np.savez(
                cache / "tmp.npz",
                hit=(pred == r[:, None, 16:]).all(2).numpy(),
                feat=feat.numpy(),
            )
            (cache / "tmp.npz").replace(f)
        with np.load(f) as d:
            hits.append(d["hit"])
            feats.append(d["feat"])
        print(i, flush=True)
    assert hashes == list(map(p.fingerprint, models))
    np.savez("features.npz", x=np.concatenate(feats))
    names = [
        "14m",
        "31m",
        "mean",
        "14a",
        "14m_mlp",
        "31a",
        "31m_mlp",
        "weight14",
        "weight31",
        "noise14a",
        "noise14m",
        "noise31a",
        "noise31m",
    ]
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
