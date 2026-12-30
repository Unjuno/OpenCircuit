"""Offline counterfactuals. Each path decodes its own second token."""

import hashlib, json, time, resource, platform
from pathlib import Path
import torch as t
import numpy as np
import transformers
from transformers import GPTNeoXForCausalLM
from tokenizers import Tokenizer

C = json.loads(Path("config.yaml").read_text())
B = C["batch"]
root = Path("/tmp")


def digest(x):
    return hashlib.sha256(x).hexdigest()


def fingerprint(m):
    h = hashlib.sha256()
    for x in m.state_dict().values():
        h.update(x.numpy().tobytes())
    return h.hexdigest()


def data(follow=False):
    tokenizer = Tokenizer.from_file("/tmp/14/tokenizer.json")
    seen = set()
    rows = []
    for book, start, count in [
        (1342, 703, sum(C[k] for k in ("train", "calibration", "validation"))),
        (84, 104, C["test"]) if follow else (11, 57, C["test"]),
    ]:
        lines = (
            (root / f"{book}.txt")
            .read_text()
            .split("*** END OF THE PROJECT")[0]
            .splitlines()
        )
        ids = tokenizer.encode(" ".join(" ".join(lines[start:]).split())).ids
        n = C["prompt"] + 2
        added = 0
        for i in range(0, len(ids) - n + 1, n):
            key = tuple(ids[i : i + n - 2])
            if key not in seen:
                seen.add(key)
                rows.append(ids[i : i + n])
                added += 1
                if added == count:
                    break
        assert added == count
    return t.tensor(rows)


def capture(name):
    def hook(module, args, output):
        if args[0].ndim != 3:
            return
        v = output if isinstance(output, t.Tensor) else output[0]
        state[name] = v[:, -1]
        state[name + "in"] = args[0][:, -1]

    return hook


state = {}


def native(x):
    for m in models:
        m.gpt_neox(x, use_cache=False)
    return [state[k] for k in ("0m", "0a", "1m", "1a")]


def align(x, y):
    a, b = x.mean(0), y.mean(0)
    z = x - a
    return a, b, t.linalg.solve(z.T @ z + C["ridge"] * t.eye(z.size(1)), z.T @ (y - b))


def paths(x):
    h = native(x)
    small, big = models
    u, v = [m.embed_out(state[str(i) + "n"]) for i, m in enumerate(models)]
    base = (u + v) / 2
    delta = [
        ((h[i] - a) @ w + b - h[i + 2]) * C["scale"] for i, (a, b, w) in enumerate(maps)
    ]

    def mix(d):
        z = big.gpt_neox.final_layer_norm(state["1nin"] + d)
        return (u + big.embed_out(z)) / 2

    logits = [u, v, base, mix(delta[0]), mix(delta[1]), mix(sum(delta))]
    out = []
    for l in logits[:3]:
        top = l.log_softmax(1).topk(2).values
        out.extend([top[:, 0], top[:, 0] - top[:, 1]])
    out.append((u.argmax(1) == v.argmax(1)).float())
    stats = t.stack(
        [
            a.norm(dim=1)
            for a in [state[k + "in"] for k in ("0m", "0a", "1m", "1a")] + h + delta
        ],
        1,
    )
    return (
        t.stack([l.argmax(1) for l in logits], 1),
        t.stack(out, 1),
        stats,
        t.cat(h, 1),
    )


def batch(rows):
    x = rows[:, :-2]
    first, o, s, h = paths(x)
    pairs, idx = t.stack(
        [t.arange(len(x)).repeat_interleave(6), first.flatten()], 1
    ).unique(dim=0, return_inverse=True)
    prefixes = t.cat([x[pairs[:, 0]], pairs[:, 1:]], 1)
    second = t.cat([paths(z)[0] for z in prefixes.split(B)])
    last = second[idx, t.arange(6).repeat(len(x))].reshape_as(first)
    return dict(
        pred=t.stack([first, last], 2),
        y=rows[:, -2:],
        o=o,
        s=s,
        h=h,
        prefixes=t.tensor([len(pairs)]),
    )


@t.no_grad()
def main(follow=False):
    global models, maps
    t.set_num_threads(4)
    start = time.monotonic()
    files = [root / f"{i}.txt" for i in [84 if follow else 11, 1342]] + [
        root / m / f
        for m in ["14", "31"]
        for f in ["config.json", "tokenizer.json", "model.safetensors"]
    ]
    hashes = {str(p): digest(p.read_bytes()) for p in files}
    assert hashes["/tmp/14/tokenizer.json"] == hashes["/tmp/31/tokenizer.json"]
    rows = data(follow)
    models = [
        GPTNeoXForCausalLM.from_pretrained(
            "/tmp/" + m, attn_implementation="eager", local_files_only=True
        )
        .eval()
        .requires_grad_(False)
        for m in ("14", "31")
    ]
    before = list(map(fingerprint, models))
    for i, m in enumerate(models):
        layer = m.gpt_neox.layers[-1]
        for k, module in [
            ("m", layer.mlp),
            ("a", layer.attention),
            ("n", m.gpt_neox.final_layer_norm),
        ]:
            module.register_forward_hook(capture(str(i) + k))
    train = C["train"]
    features = [t.cat(z) for z in zip(*(native(x) for x in rows[:train, :-2].split(B)))]
    maps = [align(features[i], features[i + 2]) for i in range(2)]
    key = digest(
        Path(__file__).read_bytes()
        + str((C, hashes, before, transformers.__version__, t.__version__)).encode()
    )
    cache = root / key
    cache.mkdir(exist_ok=True)
    chunks = []
    for i, x in enumerate((rows[-C["test"] :] if follow else rows[train:]).split(B)):
        p = cache / f"{i}.npz"
        if not p.exists():
            tmp = cache / "tmp.npz"
            tick = time.monotonic()
            d = batch(x)
            np.savez(tmp, **d, seconds=[time.monotonic() - tick])
            tmp.replace(p)
        chunks.append(dict(np.load(p)))
        if i % 10 == 0:
            print(i, flush=True)
    assert before == list(map(fingerprint, models))
    np.savez(
        "fresh.npz" if follow else "paths.npz",
        **{k: np.concatenate([d[k] for d in chunks]) for k in chunks[0]},
    )
    env = dict(
        files=hashes,
        frozen_before_and_after=before,
        parameters=[sum(p.numel() for p in m.parameters()) for m in models],
        seconds=time.monotonic() - start,
        peak_kib=resource.getrusage(0).ru_maxrss,
        python=platform.python_version(),
        torch=t.__version__,
        transformers=transformers.__version__,
        cpu_threads=4,
        cache=key,
        bytes=sum(p.stat().st_size for p in files),
    )
    Path("fresh_environment.json" if follow else "environment.json").write_text(
        json.dumps(env, indent=2)
    )


if __name__ == "__main__":
    import sys

    main("--fresh" in sys.argv)
