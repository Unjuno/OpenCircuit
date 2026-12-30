import sys, time, resource
from cycles import cfg, encode, examples, np, json, Path
from design import select

sys.path.insert(0, "../272")
from run import models, t


def loss(host, donor, b, gates):
    with t.no_grad():
        cache = host.model(b[:, :-4], use_cache=True).past_key_values
    hooks = []

    def swap(row, source, query):
        def forward(module, args, out):
            delta = source.weight - module.weight
            gate = row.repeat_interleave(64)
            if query:
                return out + t.nn.functional.linear(args[0], delta) * gate
            return out + t.nn.functional.linear(args[0] * gate, delta)

        return forward

    try:
        for a, d, row in zip(host.model.layers, donor.model.layers, gates):
            for name in ["q_proj", "o_proj"]:
                module = getattr(a.self_attn, name)
                source = getattr(d.self_attn, name)
                assert module.bias is None and source.bias is None
                hooks.append(
                    module.register_forward_hook(swap(row, source, name == "q_proj"))
                )
        state = host.model(b[:, -4:-1], past_key_values=cache, use_cache=True)
        logits = host.lm_head(state.last_hidden_state)
        return t.nn.functional.cross_entropy(
            logits.flatten(0, 1).double(), b[:, -3:].flatten(), reduction="sum"
        )
    finally:
        for h in hooks:
            h.remove()


def main():
    start = time.monotonic()
    t.set_num_threads(3)
    nets, fp, expected = models()
    data = encode(cfg["models"][3])
    rows = []
    for i in range(0, len(data), 19):
        for j in [0, 7]:
            b = t.tensor(data[i + j : i + (7 if j == 0 else 19)])
            z = t.zeros(30, 9, requires_grad=True)
            v = loss(*nets, b, z)
            g = t.autograd.grad(v, z)[0]
            rows.append(np.r_[len(b), v.item(), g.numpy().ravel()])
            if i == 0 and j == 0:
                direction = g / g.norm()
                with t.no_grad():
                    diff = (
                        loss(*nets, b, direction * 0.02)
                        - loss(*nets, b, -direction * 0.02)
                    ).item() / 0.04
                check = [g.norm().item(), diff]
                np.testing.assert_allclose(*check, rtol=0.03, atol=0.002)
            print(i, j, flush=True)
    assert list(map(fp, nets)) == expected
    a = np.array(rows)
    np.savetxt("gradient.csv", a, delimiter=",")
    Path("lock.json").write_text(json.dumps(select(a[:, 2:].sum(0)), indent=2))
    Path("environment.json").write_text(
        json.dumps(
            dict(
                frozen=expected,
                updated=0,
                check=check,
                seconds=time.monotonic() - start,
                peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            ),
            indent=2,
        )
    )
