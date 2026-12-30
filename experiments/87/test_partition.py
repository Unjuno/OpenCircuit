import unittest
import numpy as np
from evaluate import partition


class Test(unittest.TestCase):
    def test_cases(self):
        c = np.array([[[1, 0], [0, 1]], [[0, 0], [1, 1]], [[1, 0], [1, 0]]], bool)
        y = np.array([[1, 1], [1, 1], [0, 1]], bool)
        np.testing.assert_equal(
            partition(c, y), [[0, 1, 1, 0, 0], [0, 0, 0, 1, 0], [1, 1, 0, 0, 1]]
        )
