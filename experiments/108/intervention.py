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
