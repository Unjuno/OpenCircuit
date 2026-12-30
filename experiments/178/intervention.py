def replacement(donor, mode):
    def hook(module, args, output):
        if mode == "masked":
            return output.new_zeros(output.shape)
        proposed = donor(args[0])
        if mode == "plus":
            return proposed
        if mode == "minus":
            return 2 * output - proposed
        raise ValueError(mode)

    return hook
