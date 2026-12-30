def render(q, y, k):
    if k & 1:
        q = q.replace("=>", "->")
    if k & 2:
        mapping = str.maketrans("-/", "/-")
        q = q.translate(mapping)
        y = y.translate(mapping)
    return q, y
