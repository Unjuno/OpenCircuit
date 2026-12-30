def mask(head):
    def hook(module, args):
        z = args[0].clone()
        i = (head % 9) * 64
        z[:, -3:, i : i + 64] = 0
        return (z,)

    return hook


def zero_output(module, args, output):
    z = output.clone()
    z[:, -3:] = 0
    return z


def match(delta, reference):
    centered = delta - delta.mean(-1, keepdim=True)
    rms = centered.square().mean(-1, keepdim=True).sqrt()
    target = reference.std(-1, correction=0, keepdim=True)
    return centered * (target / rms.clamp_min(1e-12))


def decompose(base, delta, target):
    lp = base.log_softmax(-1)
    p = lp.exp()
    shifted = (base + delta).log_softmax(-1)
    slope = delta.gather(-1, target[..., None]).squeeze(-1) - (p * delta).sum(-1)
    kl = (p * (lp - shifted)).sum(-1)
    return slope, kl


def donor_features(lp, other):
    import torch as t
    import math

    mix = t.logaddexp(lp, other) - math.log(2)
    js = ((lp.exp() * (lp - mix)).sum(-1) + (other.exp() * (other - mix)).sum(-1)) / 2
    return [-(other.exp() * other).sum(-1), lp.argmax(-1) == other.argmax(-1), js]
