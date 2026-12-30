def group(ids, j, end, unique=False):
    valid = ids[j : j + 10]
    rows = [valid + ids[j - 3 : j] + valid]
    k = j + 16
    while len(rows) < 5:
        assert k + 3 <= end
        if ids[k] != valid[7] and (
            not unique or all(ids[k : k + 3] != row[7:10] for row in rows)
        ):
            rows.append(valid[:7] + ids[k : k + 3] + ids[j - 3 : j] + valid)
            k += 3
        else:
            k += 1
    return rows


def mask(n):
    def hook(module, args, out):
        y = out.clone()
        y[:, -n:] = 0
        return y

    return hook


def remove_head(head, end):
    def hook(module, args):
        y = args[0].clone()
        y[list(range(len(end))), end, 32 * head : 32 * (head + 1)] = 0
        return (y,)

    return hook
