def matched(ids, left, right):
    mid = (left + right) // 2
    j = mid + 150
    assert next(i for i in range(mid + 100, j - 2) if ids[i] != ids[mid + 7]) + 3 <= j
    end = right
    target = ids[j : j + 10]
    tail = ids[j + 50 : j + 53] + target
    out = [target + tail]
    k = j + 100
    while len(out) < 5:
        assert k + 3 <= end
        if ids[k] != target[7]:
            out.append(target[:7] + ids[k : k + 3] + tail)
            k += 3
        else:
            k += 1
    return out
