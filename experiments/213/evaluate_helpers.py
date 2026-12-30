def balanced(y):
    z = y.reshape(-1, 4)
    return (z[:, 0] + z[:, 1:].mean(1)) / 2
