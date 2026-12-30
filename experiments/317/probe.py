from book import *
import sys

sys.path.insert(0, "../272")
from run import models, t, Tokenizer


def inputs(tok):
    x = np.loadtxt("../314/generated.csv", delimiter=",", dtype=int).reshape(40, 5, 8)[
        :, 1
    ]
    rows = []
    for (a, b, c), r in zip(panel(), x):
        ids = tok.encode(prompt(a), add_special_tokens=False).ids
        k = next(i + 1 for i, v in enumerate(r) if tok.decode([int(v)]) == ",")
        rows.append((ids + r[:k].tolist(), k))
    return rows


def pad(rows):
    n = max(map(len, rows))
    x = t.tensor([[0] * (n - len(r)) + r for r in rows])
    mask = t.tensor([[0] * (n - len(r)) + [1] * len(r) for r in rows])
    return x, mask


def apply(m, g):
    def gate(v):
        def hook(module, args):
            return (args[0] * v.repeat_interleave(64, dim=-1).unsqueeze(1),)

        return hook

    return [
        layer.self_attn.o_proj.register_forward_pre_hook(gate(g[:, j]))
        for j, layer in enumerate(m.model.layers)
    ]


def states(m, rows):
    x, mask = pad(rows)
    pos = (mask.cumsum(1) - 1).clamp_min(0)
    cache = m.model(
        x[:, :-1], attention_mask=mask[:, :-1], position_ids=pos[:, :-1], use_cache=True
    ).past_key_values
    return x[:, -1:], mask, cache


def step(m, x, mask, cache, g=None):
    hooks = [] if g is None else apply(m, g)
    try:
        h = m.model(
            x,
            attention_mask=mask,
            position_ids=mask.sum(1, keepdim=True) - 1,
            past_key_values=cache,
            use_cache=True,
        )
        return m.lm_head(h.last_hidden_state[:, -1])
    finally:
        for hook in hooks:
            hook.remove()
