def combine(a, b):
    return list(dict.fromkeys(i for pair in zip(a[:4], b[:4]) for i in pair))
