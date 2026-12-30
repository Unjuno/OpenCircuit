def pair(ids, left, right):
    j = (left + 7 * right) // 8
    assert j - 3 >= (left + 3 * right) // 4 + 23 and j + 19 <= right
    k = next(i for i in range(j + 16, right - 2) if ids[i] != ids[j + 7])
    valid = ids[j : j + 10]
    false = valid[:7] + ids[k : k + 3]
    return [prefix + ids[j - 3 : j] + valid for prefix in (valid, false)]


def mask(n):
    def hook(module, args):
        v = args[0].clone()
        v[:, -n:, 384:448] = 0
        return (v,)

    return hook
