import numpy as np
from run import excess, main

if __name__ == "__main__":
    g = np.array([[1, -1], [1, 1]])
    s = np.array([[1, 0], [1, 1]])
    np.testing.assert_array_equal(excess(g, s), [0, 1])
    main()
