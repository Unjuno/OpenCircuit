import unittest
import numpy as np
from run import controls


class Test(unittest.TestCase):
    def test(self):
        old = np.array([0, 1, 4, 5, 6, 0, 0, 0])
        new = old.copy()
        new[-2:] = 7
        f = np.zeros((8, 17))
        f[4, 10] = 1
        f[3, 11] = 2
        top, gap, matched = controls(f, old, new).T
        np.testing.assert_array_equal(np.flatnonzero(top == 7), [4])
        np.testing.assert_array_equal(np.flatnonzero(gap == 7), [3])
        np.testing.assert_array_equal(np.flatnonzero(matched == 7), [0, 4])
