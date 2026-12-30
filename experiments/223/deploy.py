"""Route before month generation without executing both branches."""

import torch as t
import numpy as np
from fit import score


@t.no_grad()
def greedy(m, x, donor_logits, controller):
    cache = None
    out = []
    b = x
    for _ in range(4):
        state = m.model(b, past_key_values=cache, use_cache=True)
        cache = state.past_key_values
        hidden = state.last_hidden_state[:, -1]
        logits = m.lm_head(hidden)
        b = logits.argmax(1, keepdim=True)
        out.append(b)
    projection = t.tensor(
        np.random.default_rng(22301).normal(size=(hidden.shape[1], 16))
        / np.sqrt(hidden.shape[1])
    )
    lp = logits.double().log_softmax(1)
    top = lp.topk(2).values
    f = t.column_stack(
        [
            top[:, 0] - top[:, 1],
            -(lp.exp() * lp).sum(1),
            hidden.double() @ projection,
            t.as_tensor(donor_logits),
        ]
    )
    action = score(f.numpy(), controller) >= controller["threshold"]

    # Apply a per-sample multiplier only at the chosen head.
    def hook(module, args):
        y = args[0].clone()
        y[t.as_tensor(action), :, :64] *= 2
        return (y,)

    handle = m.model.layers[23].self_attn.o_proj.register_forward_pre_hook(hook)
    try:
        for _ in range(2):
            state = m.model(b, past_key_values=cache, use_cache=True)
            cache = state.past_key_values
            b = m.lm_head(state.last_hidden_state[:, -1]).argmax(1, keepdim=True)
            out.append(b)
    finally:
        handle.remove()
    return t.cat(out, 1).numpy(), action
