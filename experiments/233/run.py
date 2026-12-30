from addition import np, json, Path, examples
from arms import arms
import torch as t
import time, resource, sys, hashlib, runpy
from transformers import LlamaForCausalLM
from tokenizers import Tokenizer

sys.path.insert(1, "../212")


def blend(a, b, index):
    return (a + (b if index is None else b[..., index])) * 0.5


def step(m, cache, b, layer=None, save=None, index=None):
    handle = None
    if layer is not None:

        def modify(module, args, out):
            if not save:
                save.append(out)
                return out
            return blend(out, save[0], index)

        handle = m.model.layers[layer].self_attn.o_proj.register_forward_hook(modify)
    try:
        return m.model(b, past_key_values=cache, use_cache=True).last_hidden_state[
            :, -1
        ]
    finally:
        if handle is not None:
            handle.remove()


@t.no_grad()
def batch(nets, x):
    states = [m.model(x, use_cache=True) for m in nets]
    caches = [s.past_key_values for s in states]
    pre = [m.lm_head(s.last_hidden_state[:, -1]) for m, s in zip(nets, states)]

    def mix(logits):
        return sum(z.double().softmax(1) for z in logits)

    out = []
    for h, l, p in [(0, None, False), (1, None, False), (2, None, False)] + arms:
        index = np.random.default_rng(23301 + l).permutation(576) if p else None
        b = (pre[h] if h < 2 else mix(pre)).argmax(1, keepdim=True)
        out.append(b)
        for _ in range(2):
            if h == 2:
                logits = mix([m.lm_head(step(m, c, b)) for m, c in zip(nets, caches)])
            else:
                saved = []
                if l is not None:
                    step(nets[1 - h], caches[1 - h], b, l, saved)
                logits = nets[h].lm_head(step(nets[h], caches[h], b, l, saved, index))
            b = logits.argmax(1, keepdim=True)
            out.append(b)
        for c in caches:
            c.crop(x.shape[1])
    return t.cat(out, 1).numpy()


def main():
    start = time.monotonic()
    t.set_num_threads(3)
    paths = ["/tmp/SmolLM2-135M" + k for k in ["", "-Instruct"]]
    tok = [Tokenizer.from_file(p + "/tokenizer.json") for p in paths]
    assert tok[0].get_vocab(False) == tok[1].get_vocab(False)
    rows = list(examples("train"))

    def encode(tokenizer):
        def ids(s):
            return tokenizer.encode(s, add_special_tokens=False).ids

        assert all(
            ids(q + y) == ids(q) + ids(y) and len(ids(y)) == 3 for q, y, _ in rows
        )
        return t.tensor([ids(q + y) for q, y, _ in rows])

    data = encode(tok[0])
    assert t.equal(data, encode(tok[1]))
    nets = [
        LlamaForCausalLM.from_pretrained(
            p, attn_implementation="eager", local_files_only=True
        )
        .eval()
        .requires_grad_(False)
        for p in paths
    ]
    fp = runpy.run_path("../207/run.py")["source"]["p"]["fingerprint"]
    expected = json.loads(Path("../27/environment.json").read_text())["frozen"]
    assert list(map(fp, nets)) == expected
    key = hashlib.sha256(
        Path(__file__).read_bytes()
        + Path("arms.py").read_bytes()
        + data.numpy().tobytes()
        + str((expected, t.__version__)).encode()
    )
    root = Path("/tmp") / key.hexdigest()
    root.mkdir(exist_ok=True)
    out = []
    for i, r in enumerate(data.split(32)):
        p = root / f"{i}.npy"
        if not p.exists():
            np.save(root / "tmp.npy", batch(nets, r[:, :-3]))
            (root / "tmp.npy").replace(p)
        out.append(np.load(p))
        print(i, flush=True)
    assert list(map(fp, nets)) == expected
    np.savetxt(
        "actions.csv",
        np.column_stack([data[:, -3:].numpy(), np.vstack(out)]),
        delimiter=",",
        fmt="%d",
    )
    Path("environment.json").write_text(
        json.dumps(
            dict(
                seconds=time.monotonic() - start,
                peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                frozen=expected,
                updated=0,
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
