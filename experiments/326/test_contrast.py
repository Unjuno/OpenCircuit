from run import *
import unittest


class Test(unittest.TestCase):
    def test_exclusion(self):
        s = np.log([[1.0, 2.0], [3.0, 2.0], [5.0, 2.0]])
        a, b = contrast(s)
        np.testing.assert_allclose(np.exp(a[0]), [0.25, 1])
        np.testing.assert_allclose(np.exp(b[0]), [1 / np.sqrt(15), 1])

    def test_stability(self):
        np.testing.assert_allclose(contrast(np.full((4, 3), -1000.0)), 0, atol=1e-10)
