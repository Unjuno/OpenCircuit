import sys, time, resource, json, importlib.util
from pathlib import Path
import numpy as np
import torch as t

spec = importlib.util.spec_from_file_location("pilot", "../11/run.py")
p = importlib.util.module_from_spec(spec)
spec.loader.exec_module(p)


def windows():
    tok = p.Tokenizer.from_file("/tmp/14/tokenizer.json")
    seen = set()
    rows = []
    for book, start, skip, count in [(1342, 703, 3000, 2560), (2701, 862, 0, 1024)]:
        text = " ".join(Path(f"/tmp/{book}.txt").read_text().splitlines()[start:])
        ids = tok.encode(" ".join(text.split())).ids
        seen.update(tuple(ids[i : i + 16]) for i in range(0, 18 * skip, 18))
        n = 0
        for i in range(skip * 18, len(ids) - 17, 18):
            key = tuple(ids[i : i + 16])
            if key in seen:
                continue
            seen.add(key)
            rows.append(ids[i : i + 18])
            n += 1
            if n == count:
                break
        assert n == count
    return t.tensor(rows)


def paths(x, noise):
    _, small, _, large = p.native(x)
    m, b = p.models
    u, v = [model.embed_out(p.state[str(i) + "n"]) for i, model in enumerate(p.models)]
    a, c, w = alignment
    translated = (small - a) @ w + c
    z = p.state["1nin"] - large * 0.5

    def mix(y):
        return (u + b.embed_out(b.gpt_neox.final_layer_norm(y))) / 2

    logits = [
        u,
        v,
        (u + v) / 2,
        mix(z + translated * 0.5),
        mix(z),
        mix(z + noise * 0.5),
    ]
    features = [h.norm(dim=1) for h in (small, large, translated, translated - large)]
    for l in logits[:3]:
        top = l.log_softmax(1).topk(2).values
        features.extend([top[:, 0], top[:, 0] - top[:, 1]])
    features.append((u.argmax(1) == v.argmax(1)).float())
    return logits, t.stack(features, 1)


def batch(x, noise):
    logits, f = paths(x, noise)
    first = t.stack([l.argmax(1) for l in logits], 1)
    pairs, idx = t.stack(
        [t.arange(len(x)).repeat_interleave(6), first.flatten()], 1
    ).unique(dim=0, return_inverse=True)
    seconds = []
    for r in pairs.split(32):
        ls, _ = paths(t.cat([x[r[:, 0]], r[:, 1:]], 1), noise[r[:, 0]])
        seconds.append(t.stack([l.argmax(1) for l in ls], 1))
    last = t.cat(seconds)[idx, t.arange(6).repeat(len(x))].reshape_as(first)
    return logits, dict(
        pred=t.stack([first, last], 2), features=f, prefixes=[len(pairs)]
    )


@t.no_grad()
def main():
    global alignment
    t.set_num_threads(4)
    start = time.monotonic()
    rows = windows()
    p.models = [
        p.GPTNeoXForCausalLM.from_pretrained(
            "/tmp/" + m, attn_implementation="eager", local_files_only=True
        )
        .eval()
        .requires_grad_(False)
        for m in ("14", "31")
    ]
    hashes = list(map(p.fingerprint, p.models))
    assert (
        hashes == json.load(open("../11/environment.json"))["frozen_before_and_after"]
    )
    for i, m in enumerate(p.models):
        l = m.gpt_neox.layers[-1]
        for k, module in [
            ("m", l.mlp),
            ("a", l.attention),
            ("n", m.gpt_neox.final_layer_norm),
        ]:
            module.register_forward_hook(p.capture(str(i) + k))
    x, y = [
        t.cat(h) for h in zip(*(p.native(z)[1::2] for z in rows[:1024, :16].split(32)))
    ]
    alignment = p.align(x, y)
    a, c, w = alignment
    noise = ((x - a) @ w + c)[
        t.randint(1024, (2560,), generator=t.Generator().manual_seed(12))
    ]
    key = p.digest(
        Path(__file__).read_bytes()
        + Path("../11/run.py").read_bytes()
        + rows.numpy().tobytes()
        + str((hashes, p.C)).encode()
    )
    cache = Path("/tmp") / key
    cache.mkdir(exist_ok=True)
    chunks = []
    for i, r in enumerate(rows[1024:].split(32)):
        file = cache / f"{i}.npz"
        if not file.exists():
            tick = time.monotonic()
            logits, d = batch(r[:, :16], noise[i * 32 : (i + 1) * 32])
            d["logp"] = t.stack(
                [l.log_softmax(1)[t.arange(32), r[:, 16]] for l in logits], 1
            )
            tmp = cache / "tmp.npz"
            np.savez(tmp, **d, y=r[:, 16:], seconds=[time.monotonic() - tick])
            tmp.replace(file)
        chunks.append(dict(np.load(file)))
        if i % 10 == 0:
            print(i, flush=True)
    assert hashes == list(map(p.fingerprint, p.models))
    np.savez(
        "paths.npz", **{k: np.concatenate([d[k] for d in chunks]) for k in chunks[0]}
    )
    Path("environment.json").write_text(
        json.dumps(
            dict(
                cache=key,
                seconds=time.monotonic() - start,
                peak_kib=resource.getrusage(0).ru_maxrss,
                frozen=hashes,
                torch=t.__version__,
                python=sys.version,
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
