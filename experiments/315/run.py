def repeat(s):
    a = s.split(", ")
    return len(a) == 2 and a[0] == a[1] and bool(a[0])
