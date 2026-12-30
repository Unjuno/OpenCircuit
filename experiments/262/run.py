from lists import np, json, Path, examples

import torch as t
import time, resource, sys, hashlib, runpy
from transformers import LlamaForCausalLM
from tokenizers import Tokenizer

sys.path.insert(1, "../212")


def project(host, donor, mask, scale):
    q = mask.repeat_interleave(64)
    query = t.where(q[:, None], donor.q_proj.weight, host.q_proj.weight)
    out = t.where(q[None, :], donor.o_proj.weight, host.o_proj.weight)
    return query, out, scale.repeat_interleave(64)


def install(host, donor, mask, scale):
    handles = []

    def replace(weights, gain=None):
        def hook(module, args, out):
            x = args[0] if gain is None else args[0] * gain
            return t.nn.functional.linear(x, weights)

        return hook

    for h, d, m, z in zip(host.model.layers, donor.model.layers, mask, scale):
        if not m.any() and (z == 1).all():
            continue
        h, d = h.self_attn, d.self_attn
        assert h.o_proj.bias is None and h.q_proj.bias is None
        q, o, g = project(h, d, m, z)
        handles.append(h.q_proj.register_forward_hook(replace(q)))
        handles.append(h.o_proj.register_forward_hook(replace(o, g)))
    return handles


choices = t.tensor(
    json.loads(Path("../254/lock.json").read_text())[3], dtype=t.float32
).reshape(3, 30, 9)


random = (
    t.tensor(json.loads(Path("../251/lock.json").read_text())[4]).reshape(30, 9) != 1
)
masks = t.stack(
    [t.zeros_like(choices, dtype=t.bool), choices != 1, random.expand_as(choices)]
)


@t.no_grad()
def batch(nets, x):
    host, donor = nets
    states = [m.model(x, use_cache=True) for m in nets]
    caches = [s.past_key_values for s in states]
    pre = [m.lm_head(s.last_hidden_state[:, -1]) for m, s in zip(nets, states)]
    out = []
    for selected in [[0], [1], [0, 1]]:
        logits = [pre[i] for i in selected]
        for j in range(9):
            token = sum(l.double().softmax(1) for l in logits).argmax(1, keepdim=True)
            out.append(token)
            if j < 8:
                logits = [
                    nets[i].lm_head(
                        nets[i]
                        .model(token, past_key_values=caches[i], use_cache=True)
                        .last_hidden_state[:, -1]
                    )
                    for i in selected
                ]
        for c in caches:
            c.crop(x.shape[1])
    cache = caches[0]
    first = pre[0].argmax(1, keepdim=True)
    for mask in masks:
        token = first
        out.append(first)
        for j in range(8):
            handles = (
                install(host, donor, mask[j // 3], choices[j // 3])
                if j % 3 == 0
                else []
            )
            try:
                state = host.model(token, past_key_values=cache, use_cache=True)
            finally:
                for h in handles:
                    h.remove()
            token = host.lm_head(state.last_hidden_state[:, -1]).argmax(1, keepdim=True)
            out.append(token)
        cache.crop(x.shape[1])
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
                ids(q + y) == ids(q) + ids(y) and len(ids(y)) == 9 for q, y in rows
            )
            return t.tensor([ids(q + y) for q, y in rows])

        data = encode(tok[0])
        lengths[op] = data.shape[1] - 9
        assert t.equal(data, encode(tok[1]))
        key = hashlib.sha256(
            Path(__file__).read_bytes()
            + masks.numpy().tobytes()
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
                np.save(root / "tmp.npy", batch(nets, r[:, :-9]))
                (root / "tmp.npy").replace(p)
            out.append(np.load(p))
            print(op, i, flush=True)
        assert list(map(fp, nets)) == expected
        np.savetxt(
            op + ".csv",
            np.column_stack([data[:, -9:].numpy(), np.vstack(out)]),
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
