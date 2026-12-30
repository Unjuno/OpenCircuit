from lists import np, json, Path, examples

import torch as t
import time, resource, sys, hashlib, runpy
from transformers import LlamaForCausalLM
from tokenizers import Tokenizer

sys.path.insert(1, "../212")


def step(m, b, cache, z):
    handles = []

    def hook(row):
        def apply(module, args):
            return (args[0] * row.repeat_interleave(64),)

        return apply

    try:
        for l, r in zip(m.model.layers, z):
            handles.append(l.self_attn.o_proj.register_forward_pre_hook(hook(r)))
        state = m.model(b, past_key_values=cache, use_cache=True)
        return m.lm_head(state.last_hidden_state[:, -1])
    finally:
        for h in handles:
            h.remove()


choices = t.tensor(
    json.loads(Path("../254/lock.json").read_text())[3], dtype=t.float32
).reshape(3, 30, 9)


@t.no_grad()
def batch(nets, x):
    states = [m.model(x, use_cache=True) for m in nets]
    caches = [s.past_key_values for s in states]
    pre = [m.lm_head(s.last_hidden_state[:, -1]) for m, s in zip(nets, states)]
    out = []
    for arm, selected in enumerate([[0], [1], [0, 1], [0], [1]]):
        logits = [pre[i] for i in selected]
        for j in range(12):
            b = sum(z.double().softmax(1) for z in logits).argmax(1, keepdim=True)
            out.append(b)
            if j < 11:
                if arm >= 3 and j in (0, 3, 6, 9):
                    logits = [
                        step(
                            nets[arm - 3],
                            b,
                            caches[arm - 3],
                            choices[[0, 1, 1, 2][j // 3]],
                        )
                    ]
                    continue
                logits = [
                    nets[i].lm_head(
                        nets[i]
                        .model(b, past_key_values=caches[i], use_cache=True)
                        .last_hidden_state[:, -1]
                    )
                    for i in selected
                ]
        for c in caches:
            c.crop(x.shape[1])
    return t.cat(out, 1).numpy()


def main():
    start = time.monotonic()
    t.set_num_threads(3)
    paths = ["/tmp/SmolLM2-135M" + k for k in ["", "-Instruct"]]
    tok = [Tokenizer.from_file(p + "/tokenizer.json") for p in paths]
    assert tok[0].get_vocab(False) == tok[1].get_vocab(False)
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
    lengths = {}
    for op in ["sort", "reverse"]:
        rows = list(examples(op))

        def encode(tokenizer):
            def ids(s):
                return tokenizer.encode(s, add_special_tokens=False).ids

            assert all(
                ids(q + y) == ids(q) + ids(y) and len(ids(y)) == 12 for q, y in rows
            )
            return t.tensor([ids(q + y) for q, y in rows])

        data = encode(tok[0])
        lengths[op] = data.shape[1] - 12
        assert t.equal(data, encode(tok[1]))
        key = hashlib.sha256(
            Path(__file__).read_bytes()
            + choices.numpy().tobytes()
            + data.numpy().tobytes()
            + str((expected, t.__version__)).encode()
        )
        root = Path("/tmp") / key.hexdigest()
        root.mkdir(exist_ok=True)
        out = []
        for i, r in enumerate(data.split(32)):
            p = root / f"{i}.npy"
            if not p.exists():
                np.save(root / "tmp.npy", batch(nets, r[:, :-12]))
                (root / "tmp.npy").replace(p)
            out.append(np.load(p))
            print(op, i, flush=True)
        assert list(map(fp, nets)) == expected
        np.savetxt(
            op + ".csv",
            np.column_stack([data[:, -12:].numpy(), np.vstack(out)]),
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
                lengths=lengths,
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
