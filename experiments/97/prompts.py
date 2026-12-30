def matched(ids, left, right):
    j = left + 40
    right = (left + right) // 2
    assert left + 23 <= j and j + 103 <= right
    cue = ids[j : j + 7]
    truth = ids[j + 7 : j + 10]
    k = next(i for i in range(j + 100, right - 2) if ids[i] != truth[0])
    other = ids[k : k + 3]
    tail = ids[j + 50 : j + 53] + cue
    good = cue + truth + tail
    bad = cue + other + tail
    return [good + truth, bad + truth]
