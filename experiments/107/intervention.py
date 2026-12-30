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
