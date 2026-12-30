import sys, time, resource, hashlib

sys.path.insert(0, "../268")
from run import t
import runpy

sys.path.insert(0, "../212")
from transformers import GPTNeoXForCausalLM
from tables268 import np, json, Path


def models():
    fp = runpy.run_path("../207/run.py")["source"]["p"]["fingerprint"]
    expected = json.loads(Path("../70/environment.json").read_text())["frozen"]
    nets = [
        GPTNeoXForCausalLM.from_pretrained(
            "/tmp/" + n, attn_implementation="eager", local_files_only=True
        )
        .eval()
        .requires_grad_(False)
        for n in ("14", "31", "70")
    ]
    assert list(map(fp, nets)) == expected
    return nets, fp, expected


def actions():
    z = np.ones((3, 48))
    z[0, json.loads(Path("../288/summary.json").read_text())["heads"]] = 1.5
    for i, k in enumerate(["31", "70"], 1):
        for n in (268, 275):
            z[i, json.loads(Path(f"../{n}/summary.json").read_text())[k]["heads"]] = 3
    return z


def install(m, z):
    def hook(g):
        def change(module, args):
            return (args[0] * g,)

        return change

    return [
        layer.attention.dense.register_forward_pre_hook(
            hook(
                t.tensor(v, dtype=t.float32).repeat_interleave(
                    m.config.hidden_size // m.config.num_attention_heads
                )
            )
        )
        for layer, v in zip(m.gpt_neox.layers, z)
        if (v != 1).any()
    ]


@t.no_grad()
def batch(nets, x, z):
    caches = [m.gpt_neox(x[:, :-1], use_cache=True).past_key_values for m in nets]
    out = []
    for arm in range(10):
        indices = [[0], [1], [2], [1, 2], [0, 1, 2]][arm % 5]
        handles = []
        for i in indices:
            if arm < 5:
                continue
            width = nets[i].config.num_attention_heads
            handles.extend(install(nets[i], z[i, : 6 * width].reshape(6, width)))
        try:
            b = x[:, -1:]
            for j in range(3):
                probs = []
                for i in indices:
                    m = nets[i]
                    state = m.gpt_neox(b, past_key_values=caches[i], use_cache=True)
                    probs.append(
                        m.embed_out(state.last_hidden_state[:, -1]).double().softmax(1)
                    )
                b = sum(probs).argmax(1, keepdim=True)
                out.append(b)
        finally:
            for h in handles:
                h.remove()
            for i in indices:
                caches[i].crop(x.shape[1] - 1)
    return t.cat(out, 1).numpy()


def main():
    start = time.monotonic()
    t.set_num_threads(3)
    nets, fp, expected = models()
    from cycles import encode, cfg

    data = encode(cfg["models"][0])
    rows = []
    for length in cfg["lengths"]:
        x = np.array([r for r in data if len(r) == 2 * length + 3])
        pred = np.vstack(
            [batch(nets, b, actions()) for b in t.tensor(x[:, :-3]).split(32)]
        )
        rows.append(np.column_stack([x[:, -3:], pred]))
    assert list(map(fp, nets)) == expected
    np.savetxt("generated.csv", np.vstack(rows), delimiter=",", fmt="%d")
    Path("environment.json").write_text(
        json.dumps(
            dict(
                frozen=expected,
                updated=0,
                seconds=time.monotonic() - start,
                peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
