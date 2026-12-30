from experiment import actions, np
import unittest


class Test(unittest.TestCase):
    def test_gain(self):
        z = actions()
        np.testing.assert_array_equal(z.sum((2, 3)), 54)
        np.testing.assert_array_equal(z[2], z[:2].mean(0))
        np.testing.assert_array_equal((z[3] > 1).sum((1, 2)), 3)
