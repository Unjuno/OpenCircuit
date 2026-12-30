def render(q, y, k):
    if k & 2:
        mapping = str.maketrans("-/", "/-")
        q = q.translate(mapping)
        y = y.translate(mapping)
    if k & 1:
        q = q.replace("=>", "->")
    return q, y
