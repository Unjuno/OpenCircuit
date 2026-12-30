def recurring(prompt):
    assert len(prompt) == 32
    return any(prompt[i : i + 2] == prompt[-2:] for i in range(27))


def select(ids, seen, n=64):
    offset = 0
    rows = []
    while offset + 34 <= len(ids) and len(rows) < 2 * n:
        prompt = tuple(ids[offset : offset + 32])
        if prompt not in seen and recurring(prompt) == (len(rows) % 2 == 0):
            seen.add(prompt)
            rows.append(ids[offset : offset + 34])
            offset += 34
        else:
            offset += 1
    assert len(rows) == 2 * n
    return rows
