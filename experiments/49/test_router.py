import numpy as np
import unittest
from policy import select, tune


class Test(unittest.TestCase):
    def test_threshold(self):
        gap = np.array([0.1, 0.2])
        h = np.eye(4)[[0, 3]]
        self.assertEqual(tune(gap, h, [0, 0.1, 1]), 0.1)
        np.testing.assert_array_equal(select(gap, 0.1), [0, 3])
        self.assertEqual(tune(gap, np.ones_like(h), [0, 0.1, 1]), 1)
