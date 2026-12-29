import numpy as np
import unittest
from evaluate import paired


class Test(unittest.TestCase):
    def test(self):
        h = np.eye(2, dtype=bool)[[0, 0, 0, 1, 1, 0, 0, 0]]
        np.testing.assert_array_equal(
            paired(h, np.zeros(8, dtype=int)), [[True, False], [False, True]]
        )
