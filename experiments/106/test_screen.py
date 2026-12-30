import unittest
import numpy as np
from evaluate import diagnostic


class Test(unittest.TestCase):
    def test_one_outlier(self):
        x = np.zeros((4, 2))
        x[0, 1] = 4
        w, l, h = diagnostic(x)
        self.assertEqual(w.sum(), 256 - 81)
        np.testing.assert_equal(l, [0, 1, 1, 1])
        self.assertEqual(h.sum(), 0)
