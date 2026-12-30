import unittest
import numpy as np
from evaluate import utility


class Test(unittest.TestCase):
    def test_pair(self):
        h = np.array([[[1, 1, 0], [0, 0, 0], [1, 0, 0]]], bool)
        c = np.zeros_like(h)
        c[0, 2, 1] = True
        np.testing.assert_equal(utility(h, c, 2, 1), [[2, 0, 0]])
        np.testing.assert_equal(utility(h, c, 2, 0.5), [[2, 0.5, 0]])
