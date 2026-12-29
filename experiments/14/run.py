import json, time, resource, sys
from pathlib import Path
import torch as t
import numpy as np

sys.path.insert(0, "../11")
import run as p

keys = ["2a", "2m", "5a", "5m"]
state = {}


def hook(k):
    def capture(module, args, kwargs, out):
        if recording:
            state[k] = (out if t.is_tensor(out) else out[0], kwargs)

    return capture


def native(x):
    global recording
    recording = True
    h = [m.gpt_neox(x, use_cache=False).last_hidden_state[:, -2:] for m in models]
    recording = False
    return h


def branch(i, k):
    return state[str(i) + k][0][:, -2:]


def rows():
    tokenizer = p.Tokenizer.from_file("/tmp/14/tokenizer.json")
    seen = set()
    data = []
    for book, n in [(1400, 1024), (74, 512), (174, 512)]:
        text = " ".join(Path(f"/tmp/{book}.txt").read_text().splitlines()[500:])
        ids = tokenizer.encode(" ".join(text.split())).ids
        assert (
            ids
            == p.Tokenizer.from_file("/tmp/70/tokenizer.json")
            .encode(" ".join(text.split()))
            .ids
        )
        for i in range(0, len(ids) - 17, 18):
            key = tuple(ids[i : i + 16])
            if key in seen:
                continue
            seen.add(key)
            data.append(ids[i : i + 18])
            n -= 1
            if not n:
                break
        assert n == 0
    return t.tensor(data)


def score(x, idx):
    a, b = models
    h, g = native(x)
    u, v = a.embed_out(h), b.embed_out(g)
    outs = [l.argmax(-1) for l in (u, v, (u + v) / 2)]
    for k in keys:
        mu, offset, w, bank = maps[k]
        transferred = (branch(0, k) - mu) @ w + offset
        start = int(k[0])
        for replacement in (transferred, 0, bank[idx]):
            z = state["1" + str(start)][0].clone()
            z[:, -2:] += 0.5 * (replacement - branch(1, k))
            for i in range(start + 1, 6):
                z = b.gpt_neox.layers[i](z, **state["1" + str(i)][1])[0]
            l = b.embed_out(b.gpt_neox.final_layer_norm(z[:, -2:]))
            outs.append((u + l).argmax(-1))
    return t.stack(outs, 1)


@t.no_grad()
def main():
    global models, maps
    t.set_num_threads(4)
    start = time.monotonic()
    data = rows()
    models = [
        p.GPTNeoXForCausalLM.from_pretrained(
            "/tmp/" + m, attn_implementation="eager", local_files_only=True
        )
        .eval()
        .requires_grad_(False)
        for m in ("70", "31")
    ]
    hashes = list(map(p.fingerprint, models))
    assert (
        hashes[1]
        == json.load(open("../11/environment.json"))["frozen_before_and_after"][1]
    )
    for j, m in enumerate(models):
        for i, l in enumerate(m.gpt_neox.layers):
            for name, module in [("", l), ("a", l.attention), ("m", l.mlp)]:
                module.register_forward_hook(
                    hook(str(j) + str(i) + name), with_kwargs=True
                )
    bank = []
    for x in data[:1024, :17].split(32):
        native(x)
        bank.append({(i, k): branch(i, k).clone() for i in range(2) for k in keys})
    maps = {}
    for k in keys:
        x, y = [t.cat([r[i, k] for r in bank]) for i in range(2)]
        a, b, w = p.align(x.flatten(0, 1), y.flatten(0, 1))
        maps[k] = (a, b, w, (x - a) @ w + b)
    shuffle = t.randint(1024, (1024,), generator=t.Generator().manual_seed(13))
    cache = Path("/tmp") / p.digest(
        Path(__file__).read_bytes()
        + data.numpy().tobytes()
        + str((p.C, hashes, t.__version__)).encode()
    )
    cache.mkdir(exist_ok=True)
    hits = []
    for i, x in enumerate(data[1024:].split(32)):
        file = cache / f"{i}.npy"
        if not file.exists():
            pred = score(x[:, :17], shuffle[i * 32 : (i + 1) * 32])
            np.save(cache / "pending.npy", (pred == x[:, None, 16:]).all(-1).numpy())
            (cache / "pending.npy").replace(file)
        hits.append(np.load(file))
        print(i, flush=True)
    assert hashes == list(map(p.fingerprint, models))
    names = ["70m", "31m", "mean"] + [
        k + "_" + s for k in keys for s in ["transfer", "attenuate", "unrelated"]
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
