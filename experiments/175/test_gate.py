import unittest
import numpy as np
from fit import fit, predict


class Abstention(unittest.TestCase):
    def test_tie(self):
        x = np.ones((16, 23))
        self.assertEqual(fit(x, x)["choice"], "never")

    def test_gain(self):
        x = np.ones((16, 23))
        x[::2, 14] = 0
        x[::2, 5] = 0
        x[1::2, 5] = 2
        lock = fit(x, x)
        self.assertEqual(lock["choice"], "gate")
        np.testing.assert_array_equal(predict(x[:, 14:], lock) > 0, x[:, 5] == 0)
