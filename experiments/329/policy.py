def donor(j, after):
    if j == 2:
        return None
    if j < 2:
        return j
    return (j - 3) ^ int(after)
