import hashlib, json, time, resource
from pathlib import Path
import numpy as np
import torch as t
import transformers
from transformers import GPTNeoXForCausalLM
from inputs import generate

C = json.loads(Path("config.yaml").read_text())


def fingerprint(m):
    h = hashlib.sha256()
    for p in m.state_dict().values():
        h.update(p.numpy().tobytes())
    return h.hexdigest()


def change(layer, ids, heads, rotate=False):
    def hook(module, args, out):
        x = args[0]
        z = x[:, -2:]
        mask = (ids[:, None] == layer * heads + t.arange(heads)).repeat_interleave(
            z.shape[-1] // heads, 1
        )
        result = out.clone()
        if rotate:
            effect = t.nn.functional.linear(z * mask[:, None], module.weight)
            result[:, -2:] -= effect.roll(1, -1)
        else:
            result[:, -2:] = t.nn.functional.linear(
                z.masked_fill(mask[:, None], 0), module.weight, module.bias
            )
        return result

    return hook


def forward(m, x, ids, rotate):
    handles = []
    try:
        for i, l in enumerate(m.gpt_neox.layers):
            if (ids // C["heads"] == i).any():
                handles.append(
                    l.attention.dense.register_forward_hook(
                        change(i, ids, C["heads"], rotate)
                    )
                )
        return m.embed_out(m.gpt_neox(x, use_cache=False).last_hidden_state[:, -2:])
    finally:
        for handle in handles:
            handle.remove()


def choose(dev, val, sign):
    best = sorted(range(len(dev)), key=lambda i: (-sign * dev[i], i))[:3]
    return min(best, key=lambda i: (-sign * val[i], i))


@t.no_grad()
def main():
    start = time.monotonic()
    t.set_num_threads(4)
    d, v, n = [C[k] for k in ["dev", "selection", "test"]]
    data = t.tensor(generate(C["seed"], d + v + n))
    m = (
        GPTNeoXForCausalLM.from_pretrained(
            "/tmp/" + C["model"], local_files_only=True, attn_implementation="eager"
        )
        .eval()
        .requires_grad_(False)
    )
    sha = fingerprint(m)
    assert sha in json.load(open("../11/environment.json"))["frozen_before_and_after"]
    count = m.config.num_hidden_layers * C["heads"]
    assert C["heads"] == m.config.num_attention_heads
    cache = (
        Path("/tmp")
        / hashlib.sha256(
            Path(__file__).read_bytes()
            + data.numpy().tobytes()
            + str((sha, C, t.__version__, transformers.__version__)).encode()
        ).hexdigest()
    )
    cache.mkdir(exist_ok=True)
    calls = 0

    def score(part, rows, ids, rotate=False):
        nonlocal calls
        f = cache / (part + ".npz")
        calls += len(rows) * 4
        if not f.exists():
            logp = []
            hits = []
            for a, j in zip(
                rows.reshape(-1, 19).split(C["batch"]),
                t.as_tensor(ids).repeat_interleave(4).split(C["batch"]),
            ):
                l = forward(m, a[:, :18], j, rotate)
                y = a[:, 17:]
                logp.append(
                    l.log_softmax(-1).gather(2, y.unsqueeze(-1)).squeeze(-1).sum(1)
                )
                hits.append((l.argmax(2) == y).all(1))
            tmp = cache / "tmp.npz"
            np.savez(
                tmp,
                lp=t.cat(logp).reshape(-1, 2, 2).mean(2),
                hit=t.cat(hits).reshape(-1, 2, 2).all(2),
            )
            tmp.replace(f)
        with np.load(f) as z:
            return z["lp"], z["hit"]

    def fixed(part, rows, i):
        return score(part, rows, np.full(len(rows), i))

    dev = data[:d]
    base = fixed("dev_base", dev, -1)[0]
    gains = []
    for i in range(count):
        gains.append((fixed(f"dev{i}", dev, i)[0] - base).mean(0))
        print("screen", i, flush=True)
    gains = np.array(gains)
    candidates = set()
    for sign in [1, -1]:
        candidates.update(
            sorted(range(count), key=lambda i: (-sign * gains[i, 0], i))[:3]
        )
    val = data[d : d + v]
    vb = fixed("val_base", val, -1)[0]
    vg = {i: (fixed(f"val{i}", val, i)[0] - vb).mean(0) for i in sorted(candidates)}
    selected = {
        k: choose(gains[:, 0], {i: g[0] for i, g in vg.items()}, s)
        for k, s in [("best", 1), ("worst", -1)]
    }
    Path("selection.json").write_text(
        json.dumps(
            dict(
                selected=selected,
                dev=gains.tolist(),
                validation={i: g.tolist() for i, g in vg.items()},
            ),
            indent=2,
        )
    )
    test = data[d + v :]
    results = {"base": fixed("test_base", test, -1)}
    rng = np.random.default_rng(C["seed"])
    for k, i in selected.items():
        rand = rng.choice([j for j in range(count) if j != i], n)
        results[k] = fixed(k, test, i)
        results[k + "_rotate"] = score(k + "_rotate", test, np.full(n, i), True)
        results[k + "_random"] = score(k + "_random", test, rand)
        print("tested", k, flush=True)
    assert sha == fingerprint(m)
    import csv

    with open("audit.csv", "w") as f:
        w = csv.writer(f)
        w.writerow(["table", "kind", "arm", "paired", "logp"])
        for k, (lp, h) in results.items():
            for i in range(n):
                for j, kind in enumerate(["number", "noun"]):
                    w.writerow([i, kind, k, int(h[i, j]), float(lp[i, j])])
    Path("environment.json").write_text(
        json.dumps(
            dict(
                seconds=time.monotonic() - start,
                cache=str(cache),
                parameters=sum(p.numel() for p in m.parameters()),
                frozen=sha,
                logical_queries=calls,
                peak_kib=resource.getrusage(0).ru_maxrss,
                torch=t.__version__,
                transformers=transformers.__version__,
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
