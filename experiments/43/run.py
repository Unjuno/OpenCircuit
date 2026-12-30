import sys, json, hashlib, time, resource
from pathlib import Path
import numpy as np
import torch as t
from tokenizers import Tokenizer
from transformers import LlamaForCausalLM

sys.path.insert(0, "../33")
from inputs import generate

path = "/tmp/SmolLM2-135M"


def tables(seed, n):
    def sig(k, count):
        rng = np.random.default_rng(k)
        return {
            tuple(sorted(zip(*(rng.choice(16, 3, replace=False) for _ in range(3)))))
            for _ in range(count)
        }

    new = sig(seed, n)
    assert len(new) == n
    for k in [*range(20, 39), 3901, 3902, 4101, 4102, 4201, 4202]:
        assert not new & sig(k, 768)
    old = Tokenizer.from_file("/tmp/14/tokenizer.json")
    tok = Tokenizer.from_file(path + "/tokenizer.json")
    texts = [old.decode(a.tolist()) for a in generate(seed, n)[:, 1].reshape(-1, 19)]
    x = np.array([v.ids for v in tok.encode_batch(texts, add_special_tokens=False)])
    assert x.shape == (2 * n, 19)
    assert all(tok.decode(r.tolist()) == s for r, s in zip(x, texts))
    assert np.array_equal(x[::2, 17:], x[::2, 2:4])
    assert np.array_equal(x[1::2, 17:], x[1::2, 12:14])
    return t.tensor(x)


def sensitivity(attentions):
    a = t.stack([w[:, :, -1, :15] for w in attentions], 1).flatten(1, 2)
    return (a[::2] - a[1::2]).abs().sum(-1) / 2


def mask(head):
    def hook(m, args):
        x = args[0].clone()
        x[:, -2:, 64 * head : 64 * (head + 1)] = 0
        return (x,)

    return hook


def measure(m, r, idx):
    h = None
    if idx >= 0:
        h = m.model.layers[idx // 9].self_attn.o_proj.register_forward_pre_hook(
            mask(idx % 9)
        )
    try:
        z = m.lm_head(m.model(r[:, :18], use_cache=False).last_hidden_state[:, -2:])
    finally:
        if h is not None:
            h.remove()
    nll = -z.log_softmax(-1).gather(-1, r[:, 17:, None]).reshape(-1, 4).mean(1)
    hit = (z.argmax(-1) == r[:, 17:]).reshape(-1, 4).all(1)
    return t.stack([hit.float(), nll], 1)


@t.no_grad()
def main():
    start = time.monotonic()
    t.set_num_threads(4)
    c = json.loads(Path("config.yaml").read_text())
    rows = tables(c["seed"], c["screen"] + c["test"])
    m = (
        LlamaForCausalLM.from_pretrained(
            path, attn_implementation="eager", local_files_only=True
        )
        .eval()
        .requires_grad_(False)
    )

    def check():
        sha = hashlib.sha256()
        for v in m.state_dict().values():
            sha.update(v.numpy().tobytes())
        assert (
            sha.hexdigest()
            == json.loads(Path("../27/environment.json").read_text())["frozen"][0]
        )
        return sha.hexdigest()

    fingerprint = check()
    cache = (
        Path("/tmp")
        / hashlib.sha256(
            Path(__file__).read_bytes()
            + rows.numpy().tobytes()
            + str((c, fingerprint, t.__version__)).encode()
        ).hexdigest()
    )
    cache.mkdir(exist_ok=True)

    def cached(key, fn):
        f = cache / (key + ".npy")
        if not f.exists():
            np.save(cache / "tmp.npy", fn().numpy())
            (cache / "tmp.npy").replace(f)
        return np.load(f)

    n = c["screen"] * 2
    scores = np.concatenate(
        [
            cached(
                f"s{i}",
                lambda: sensitivity(
                    m.model(
                        r[:, :17], output_attentions=True, use_cache=False
                    ).attentions
                ),
            )
            for i, r in enumerate(rows[:n].split(c["batch"]))
        ]
    )
    assert scores.shape == (64, 270)
    sel = int(scores.mean(0).argmax())
    ctrl = sel // 3 * 3 + (sel + 1) % 3
    np.savetxt("screen.csv", scores, delimiter=",", fmt="%.10g")
    print(sel, ctrl, flush=True)
    batches = []
    for i, r in enumerate(rows[n:].split(c["batch"])):
        batches.append(
            cached(
                f"e{i}", lambda: t.cat([measure(m, r, j) for j in [-1, sel, ctrl]], 1)
            )
        )
        print(i, flush=True)
    assert check() == fingerprint
    np.savetxt(
        "results.csv",
        np.concatenate(batches),
        delimiter=",",
        header="intact,nll,selected,nll_selected,control,nll_control",
        comments="",
        fmt="%.10g",
    )
    Path("environment.json").write_text(
        json.dumps(
            dict(
                frozen=fingerprint,
                cache=str(cache),
                seconds=time.monotonic() - start,
                peak_kib=resource.getrusage(0).ru_maxrss,
                torch=t.__version__,
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
