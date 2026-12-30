from design import *
import unittest


class Test(unittest.TestCase):
    def test(self):
        z = masks(0).reshape(25, 24)
        np.testing.assert_equal(z[0], 1)
        np.testing.assert_equal(z[1:] - 1, np.eye(24) / 2)
