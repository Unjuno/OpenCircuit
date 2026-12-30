from run import np, effect
import unittest


class Test(unittest.TestCase):
    def test_effect(self):
        x = np.array([[0, 0, 0, 0], [1, 1, 1, 1]])
        np.testing.assert_allclose(effect(x, x), [0.25, 0.25])
        np.testing.assert_allclose(effect(x * 0, x), 0)
