import unittest
import numpy as np
from run import curve


class Test(unittest.TestCase):
    def test_joint_changes(self):
        g = np.array([0.1, 0.1, 0.2, 0.3])
        b = np.array([1, 1, 0, 0])
        t = 1 - b
        np.testing.assert_array_equal(
            curve(g, b, t)[:, 1:], [[4, 1, 1], [2, 2, 0], [1, 1, 0], [0, 1, 0]]
        )
