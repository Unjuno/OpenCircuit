import numpy as np
import sys


def compress(x):
    a = x[:, 41:].reshape(-1, 4, 4, 38)
    np.testing.assert_allclose(a.sum(-1), 1, atol=1e-5)
    norms = np.linalg.norm(a, axis=3, keepdims=True)
    b = a / norms
    gram = b @ b.transpose(0, 1, 3, 2)
    i, j = np.triu_indices(4, 1)
    return np.column_stack(
        [x[:, :41], norms.reshape(len(x), 16), gram[:, :, i, j].reshape(len(x), 24)]
    )


if __name__ == "__main__":
    split = sys.argv[1]
    x = np.loadtxt(split + ".csv", delimiter=",", skiprows=1)
    assert x.shape[1] == 649 and np.isfinite(x).all()
    np.savetxt(split + "_compact.csv", compress(x), delimiter=",", fmt="%.7g")
