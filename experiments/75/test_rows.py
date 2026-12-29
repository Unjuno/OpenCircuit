import numpy as np
import unittest
from run import classify


class Test(unittest.TestCase):
    def test(self):
        v = np.tile(np.arange(9).reshape(1, 3, 3), (3, 1, 1))
        np.testing.assert_array_equal(
            classify(v, np.array([[6, 7, 8], [3, 7, 2], [9, 4, 2]])),
            [[2, 2, 1], [-1, 1, 1], [-1, -1, 0]],
        )
