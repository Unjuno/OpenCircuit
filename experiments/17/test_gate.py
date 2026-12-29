import unittest
import numpy as np
from evaluate import choose, tune, fit


class Test(unittest.TestCase):
    def test_policy(self):
        s = np.zeros((3, 4, 2))
        s[0, 2, 0] = 0.3
        s[1, 1] = [0.5, 0.7]
        s[2, 0, 0] = 0.2
        actions = [3, 4, 5, 6]
        np.testing.assert_array_equal(choose(s, actions, 0.2), [5, 2, 2])
        self.assertEqual(tune(s, np.zeros((3, 7), bool), actions), 1)

    def test_constant(self):
        pred, it, count = fit(
            np.zeros((1030, 7, 5)), np.zeros((1024, 7), bool), [3, 4, 5, 6]
        )
        self.assertEqual((pred.sum(), it, count), (0, 0, 0))
