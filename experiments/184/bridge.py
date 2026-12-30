import torch as t


def indices(receiver, donor):
    a, b = [tok.get_vocab(False) for tok in (receiver, donor)]
    blocked = set(receiver.get_added_tokens_decoder())
    excluded = set(donor.get_added_tokens_decoder())
    pairs = sorted(
        (i, b[s])
        for s, i in a.items()
        if i not in blocked and s in b and b[s] not in excluded
    )
    return t.tensor(pairs).T


def encode(receiver, donor, ids):
    text = receiver.decode(ids, skip_special_tokens=False)
    out = donor.encode(text, add_special_tokens=False).ids
    if (
        not out
        or "�" in text
        or donor.decode(out, skip_special_tokens=False) != text
        or receiver.encode(text, add_special_tokens=False).ids != ids
    ):
        return []
    return out


def project(lp, source, idx, valid):
    i, j = idx
    mapped = source[:, j].exp() * valid[:, None]
    mass = mapped.sum(1)
    assert (mass <= 1 + 1e-12).all()
    prob = lp.exp() * (1 - mass[:, None]).clamp_min(0)
    prob[:, i] += mapped
    t.testing.assert_close(prob.sum(1), t.ones_like(mass))
    return prob.log(), mass


def shift(lp, source, masked, idx, valid):
    i, j = idx
    delta = t.zeros_like(lp)
    delta[:, i] = 0.5 * (source[:, j] - masked[:, j]) * valid[:, None]
    return delta
