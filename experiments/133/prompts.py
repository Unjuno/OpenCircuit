def group(ids, j, end):
    valid = ids[j : j + 10]
    rows = [valid + ids[j - 3 : j] + valid]
    k = j + 16
    while len(rows) < 5:
        assert k + 3 <= end
        if ids[k] != valid[7]:
            rows.append(valid[:7] + ids[k : k + 3] + ids[j - 3 : j] + valid)
            k += 3
        else:
            k += 1
    return rows


def replace(n, donor):
    def hook(module, args, out):
        y = out.clone()
        y[:, -n:] = donor.forward(args[0])[:, -n:]
        return y

    return hook
