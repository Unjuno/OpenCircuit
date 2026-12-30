import sys
import hashlib, json, resource, runpy, time
from pathlib import Path
import torch as t
import numpy as np
from tokenizers import Tokenizer
from pack import compress
from fit import decision
from intervention import remove_head
from dates import tables
from transformers import GPTNeoXForCausalLM

sys.path.insert(0, "../82")
source = runpy.run_path("../82/run.py")
cfg = source["c"]
path = "/tmp/SmolLM2-135M"


methods = ["donor", "mask5", "mask6", "mask7"]


def train(split):
    a, b = [Tokenizer.from_file(f"/tmp/{i}/tokenizer.json") for i in [14, 70]]
    assert a.get_vocab(False) == b.get_vocab(False)
    rows = []
    for q, answer in (row for group in tables(cfg)[split] for row in group):
        ids = a.encode(q + answer, add_special_tokens=False).ids
        assert ids == b.encode(q + answer, add_special_tokens=False).ids
        assert ids[:-3] == a.encode(q, add_special_tokens=False).ids
        assert a.decode(ids[-3:]) == answer
        rows.append(ids)
    return t.tensor(rows)


def generate(model, x, random_heads):
    def step(tokens, collect=False):
        record = []
        if collect:
            hook = model.gpt_neox.layers[1].attention.dense.register_forward_pre_hook(
                lambda m, args: record.append(args[0][:, -1, 64:96].clone())
            )
        try:
            out = model.gpt_neox(tokens, use_cache=False, output_attentions=collect)
        finally:
            if collect:
                hook.remove()
        pred = model.embed_out(out.last_hidden_state[:, -1]).argmax(1)
        if collect:
            # Attention matrices are causal. Use the upstream layer only.
            a = out.attentions[0][:, :, -4:, :]
            features = t.cat([record[0], a.flatten(1)], 1)
            return pred, features
        return pred

    for _ in range(2):
        x = t.cat([x, step(x)[:, None]], 1)
    base, features = step(x, True)

    def mask(head):
        hook = model.gpt_neox.layers[
            head // 4
        ].attention.dense.register_forward_pre_hook(remove_head(head % 4))
        try:
            return step(x)
        finally:
            hook.remove()

    masked = mask(6)
    random = t.empty_like(base)
    for h in sorted(set(random_heads.tolist())):
        active = random_heads == h
        hook = model.gpt_neox.layers[h // 4].attention.dense.register_forward_pre_hook(
            remove_head(h % 4)
        )
        try:
            random[active] = step(x[active])
        finally:
            hook.remove()
    return t.column_stack([x[:, -2:], base, masked, random, random_heads, features])


lock = json.loads(Path("lock.json").read_text())


def live(m, x):
    saved = []

    def capture(module, args, out):
        saved.append(out[1][:, :, -4:, :].flatten(1))

    def route(module, args):
        a = args[0]
        raw = t.cat([a.new_zeros(len(x), 9), a[:, -1, 64:96], saved[0]], 1)
        f = compress(raw.numpy())[:, 9:]
        take = decision(f, lock, lock["selected"])
        saved.extend([f, take])
        y = a.clone()
        y[t.from_numpy(take), -1, 64:96] = 0
        return (y,)

    h = m.gpt_neox.layers[0].attention.register_forward_hook(capture)
    k = m.gpt_neox.layers[1].attention.dense.register_forward_pre_hook(route)
    try:
        final = m.gpt_neox(
            x, use_cache=False, output_attentions=True
        ).last_hidden_state[:, -1]
        pred = m.embed_out(final).argmax(1)
    finally:
        h.remove()
        k.remove()
    return saved[1], saved[2], pred.numpy()


def rollout(models, prompt):
    x = prompt
    for _ in range(3):
        prob = sum(
            m.embed_out(m.gpt_neox(x, use_cache=False).last_hidden_state[:, -1])
            .double()
            .softmax(1)
            for m in models
        )
        x = t.cat([x, prob.argmax(1)[:, None]], 1)
    return x[:, -3:]


def score(model, r):
    prompt = r[:, :36].clone()
    pred = generate(model[0], prompt, r[:, 39])
    features, take, token = live(model[0], t.cat([prompt, pred[:, :2].long()], 1))
    np.testing.assert_array_equal(token, np.where(take, pred[:, 3], pred[:, 2]))
    intact = rollout(model[1:], prompt)
    mean = rollout(model, prompt)
    return np.column_stack(
        [r[:, 36:39], pred[:, :6], features, intact, mean, take, token]
    )


@t.no_grad()
def main():
    split = "test"
    names = (
        [
            "target_day",
            "target_slash",
            "target_month",
            "day",
            "slash",
            "base",
            "masked",
            "random",
            "head",
        ]
        + [f"f{k}" for k in range(72)]
        + [f"{m}{k}" for m in ["70M", "mean"] for k in range(3)]
        + ["take", "token"]
    )
    start = time.monotonic()
    t.set_num_threads(3)
    rows = train(split)
    assert rows.shape == (4 * cfg["counts"][split], 39)
    heads = np.random.default_rng(cfg["seed"] + len(rows)).choice(
        np.delete(np.arange(24), 6), len(rows) // 4
    )
    rows = t.column_stack([rows, t.tensor(heads.repeat(4))])
    model = [
        GPTNeoXForCausalLM.from_pretrained(
            f"/tmp/{i}", attn_implementation="eager", local_files_only=True
        )
        .eval()
        .requires_grad_(False)
        for i in [14, 70]
    ]
    fingerprint = source["p"]["fingerprint"]
    expected = json.loads(Path("../70/environment.json").read_text())["frozen"][::2]
    assert list(map(fingerprint, model)) == expected
    key = hashlib.sha256(
        rows.numpy().tobytes() + str((cfg, expected, t.__version__)).encode()
    )
    for file in (
        __file__,
        "intervention.py",
        "dates.py",
        "original.py",
        "lock.json",
        "fit.py",
        "pack.py",
        "../164/choice.json",
        "../97/summary.json",
        "../82/run.py",
        "../82/ranking.py",
    ):
        key.update(Path(file).read_bytes())
    cache = Path("/tmp") / key.hexdigest()
    cache.mkdir(exist_ok=True)
    out = []
    for i, r in enumerate(rows.split(cfg["batch"])):
        f = cache / f"{i}.npy"
        if not f.exists():
            np.save(
                cache / "tmp.npy",
                score(model, r),
            )
            (cache / "tmp.npy").replace(f)
        out.append(np.load(f))
        print(i, flush=True)
    assert list(map(fingerprint, model)) == expected
    np.savetxt(
        split + ".csv",
        np.concatenate(out),
        fmt="%.17g",
        delimiter=",",
        header=",".join(names),
        comments="",
    )
    Path(split + "_environment.json").write_text(
        json.dumps(
            dict(
                cache=str(cache),
                torch=t.__version__,
                seconds=time.monotonic() - start,
                peak_kib=resource.getrusage(0).ru_maxrss,
                frozen=expected,
                parameters=sum(p.numel() for m in model for p in m.parameters()),
                updated=0,
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
