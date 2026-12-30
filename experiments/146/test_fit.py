from fit import np, fit
import unittest


class Test(unittest.TestCase):
    def test_scale(self):
        x = np.zeros((5, 5, 3))
        x[:, 0] = [1, 0, -1]
        self.assertEqual(fit(x), [0.25, 1, 4])
