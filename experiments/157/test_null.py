from run import np, collapse
import unittest


class Test(unittest.TestCase):
    def test_identical(self):
        w = np.arange(1, 9) / 36
        p = np.array([0.1, 0.3, 0.7])
        self.assertAlmostEqual(p @ collapse(w), p[[0, 1, 2, 2, 2, 2, 2, 2]] @ w)
