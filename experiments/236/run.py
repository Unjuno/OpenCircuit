from addition import np, json, Path, examples
from addition import fresh
import torch as t
import time, resource, sys, hashlib, runpy
from transformers import LlamaForCausalLM
from tokenizers import Tokenizer

sys.path.insert(1, "../212")


def step(m, c, b):
    return m.lm_head(
        m.model(b, past_key_values=c, use_cache=True).last_hidden_state[:, -1]
    )


def hook(row):
    def apply(module, args):
        return (args[0] * row.repeat_interleave(64),)

    return apply


@t.no_grad()
def batch(nets, x):
    states = [m.model(x, use_cache=True) for m in nets]
    caches = [s.past_key_values for s in states]
    pre = [m.lm_head(s.last_hidden_state[:, -1]) for m, s in zip(nets, states)]

    def mix(logits):
        return sum(z.double().softmax(1) for z in logits)

    out = []
    for row in t.tensor(
        json.loads(Path("../235/lock.json").read_text()), dtype=t.float32
    ):
        m = nets[1]
        b = pre[1].argmax(1, keepdim=True)
        handles = [
            l.self_attn.o_proj.register_forward_pre_hook(hook(r))
            for l, r in zip(m.model.layers, row.reshape(30, 9))
        ]
        try:
            tens = step(m, caches[1], b).argmax(1, keepdim=True)
        finally:
            for h in handles:
                h.remove()
        units = step(m, caches[1], tens).argmax(1, keepdim=True)
        out.extend([b, tens, units])
        caches[1].crop(x.shape[1])
    for average in [False, True]:
        b = (mix(pre) if average else pre[0]).argmax(1, keepdim=True)
        out.append(b)
        for _ in range(2):
            logits = (
                mix([step(m, c, b) for m, c in zip(nets, caches)])
                if average
                else step(nets[0], caches[0], b)
            )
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
    rows = list(fresh())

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
        + Path("../235/lock.json").read_bytes()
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
