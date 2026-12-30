from fit import np, fit
import unittest


class Test(unittest.TestCase):
    def test_em(self):
        w = fit(np.array([[1.0, 3.0], [1.0, 3.0]]))
        self.assertAlmostEqual(w[0], 1)
        self.assertAlmostEqual(sum(w), 1)
