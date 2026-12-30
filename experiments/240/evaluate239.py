def outcomes(x):
    return (
        (x[:, 0, None] == x[:, 3, None])
        & (x[:, 4:8].reshape(-1, 2, 2) == x[:, None, 1:3]).all(2)
    ).reshape(10, 32, 2)
