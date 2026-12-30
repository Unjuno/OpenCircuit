from cycles import np, json, Path, encode, cfg
import sys, time, resource

sys.path.insert(0, "../272")
from run import models, t


def splice(a, b, mask, query):
    m = mask.repeat_interleave(64)
    return t.where(m[:, None] if query else m[None, :], b, a)


def install(nets, heads):
    def override(w):
        return lambda module, args, out: t.nn.functional.linear(args[0], w)

    mask = t.zeros(270, dtype=t.bool)
    mask[heads] = True
    hooks = []
    for a, b, row in zip(
        nets[0].model.layers, nets[1].model.layers, mask.reshape(30, 9)
    ):
        if not row.any():
            continue
        for k in ("q_proj", "o_proj"):
            m = getattr(a.self_attn, k)
            w = splice(m.weight, getattr(b.self_attn, k).weight, row, k == "q_proj")
            hooks.append(m.register_forward_hook(override(w)))
    return hooks


@t.no_grad()
def batch(nets, x, y, arms):
    m = nets[0]
    cache = m.model(x[:, :-1], use_cache=True).past_key_values
    preds = [y]
    losses = []
    for heads in arms:
        hooks = install(nets, heads)
        try:
            b = x[:, -1:]
            for _ in range(3):
                state = m.model(b, past_key_values=cache, use_cache=True)
                b = m.lm_head(state.last_hidden_state[:, -1]).argmax(1, keepdim=True)
                preds.append(b)
            cache.crop(x.shape[1] - 1)
            state = m.model(
                t.cat([x[:, -1:], y[:, :-1]], 1), past_key_values=cache, use_cache=True
            )
            logits = m.lm_head(state.last_hidden_state)
            nll = t.nn.functional.cross_entropy(
                logits.flatten(0, 1).double(), y.flatten(), reduction="none"
            )
            losses.append(nll.reshape(-1, 3))
        finally:
            for h in hooks:
                h.remove()
            cache.crop(x.shape[1] - 1)
    other = nets[1]
    donor_cache = other.model(x[:, :-1], use_cache=True).past_key_values
    for mixture in [False, True]:
        b = x[:, -1:]
        for _ in range(3):
            h = other.model(
                b, past_key_values=donor_cache, use_cache=True
            ).last_hidden_state[:, -1]
            probs = other.lm_head(h).double().softmax(1)
            if mixture:
                h = m.model(b, past_key_values=cache, use_cache=True).last_hidden_state[
                    :, -1
                ]
                probs += m.lm_head(h).double().softmax(1)
            b = probs.argmax(1, keepdim=True)
            preds.append(b)
        donor_cache.crop(x.shape[1] - 1)
    return t.cat(preds, 1).numpy(), t.cat(losses, 1).numpy()


def main():
    start = time.monotonic()
    t.set_num_threads(3)
    assert json.loads(Path("../303/summary.json").read_text())["passed"]
    lock = json.loads(Path("../303/lock.json").read_text())
    nets, fp, expected = models()
    data = encode(cfg["models"][3])
    rows = []
    for n in cfg["lengths"]:
        for r in t.tensor([r for r in data if len(r) == 2 * n + 3]).split(32):
            rows.append(
                batch(
                    nets,
                    r[:, :-3],
                    r[:, -3:],
                    [[], lock["selected"], lock["opposite"], lock["random"]],
                )
            )
    assert list(map(fp, nets)) == expected
    for f, v, fmt in zip(["generated.csv", "nll.csv"], zip(*rows), ["%d", "%.10g"]):
        np.savetxt(f, np.vstack(v), delimiter=",", fmt=fmt)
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
