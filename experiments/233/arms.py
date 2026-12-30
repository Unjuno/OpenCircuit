arms = [(h, l, p) for h in range(2) for l in [10, 20, 25] for p in (False, True)]
names = ["base", "instruct", "average"] + [
    f"host{h}_L{l}" + ("_perm" if p else "") for h, l, p in arms
]
