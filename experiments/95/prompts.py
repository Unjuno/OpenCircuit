def matched(ids, left, right):
    j = (left + right) // 2
    assert left + 23 <= j and j + 110 <= right
    target = ids[j : j + 10]
    suffix = ids[j + 50 : j + 53] + target
    return [ids[j + 100 : j + 110] + suffix, target + suffix]
