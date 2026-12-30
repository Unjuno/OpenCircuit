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


def mask(n):
    def hook(module, args):
        v = args[0].clone()
        v[:, -n:, 384:448] = 0
        return (v,)

    return hook
