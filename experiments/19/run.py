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
    for book in (1400, 36, 1232):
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
            if count == 512:
                break
        assert count == 512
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


def score(models, x, other, common):
    (u, a), (v, b) = [effects(m, x) for m in models]
    noise = [other[:, i] - common[i] for i in range(4)]
    base = (u + v) * 0.5
    out = [l.argmax(-1) for l in (u, v, base)]
    for d in (
        a + b + list(common) + [d - common[i] for i, d in enumerate(a + b)] + noise
    ):
        out.append((base + 0.25 * d).argmax(-1))
    return t.stack(out, 1)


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
    ids = t.randint(512, (1024,), generator=t.Generator().manual_seed(19))
    bank = t.empty(512, 4, 2, 50304)
    for i, r in enumerate(rows[:512, :17].split(32)):
        bank[i * 32 : i * 32 + 32] = t.stack(
            [e for m in models for e in effects(m, r)[1]], 1
        )
    common = bank.mean(0)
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
            pred = score(models, r[:, :17], bank[ids[i * 32 : i * 32 + 32]], common)
            np.save(cache / "tmp.npy", (pred == r[:, None, 16:]).all(2).numpy())
            (cache / "tmp.npy").replace(f)
        hits.append(np.load(f))
        print(i, flush=True)
    assert hashes == list(map(p.fingerprint, models))
    names = ["14m", "31m", "mean"] + [
        group + "_" + k
        for group in ["raw", "constant", "centered", "noise"]
        for k in ["14a", "14m", "31a", "31m"]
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
