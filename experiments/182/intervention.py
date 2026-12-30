import torch


def replacement(donor, mode):
    def hook(module, args, output):
        alt = donor(args[0])
        if mode == "plus":
            return alt
        if mode == "minus":
            return 2 * output - alt
        delta = output - alt
        idx = torch.randperm(
            delta.shape[-1], generator=torch.Generator().manual_seed(mode)
        )
        change = delta[..., idx]
        torch.testing.assert_close(
            change.double().norm(dim=-1),
            delta.double().norm(dim=-1),
            rtol=1e-12,
            atol=1e-12,
        )
        result = output + change
        torch.testing.assert_close(
            (result - output).double().norm(dim=-1),
            delta.double().norm(dim=-1),
            rtol=1e-5,
            atol=1e-7,
        )
        return result

    return hook
