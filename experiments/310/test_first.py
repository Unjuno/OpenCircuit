import unittest
from run import *


class Test(unittest.TestCase):
    def test_prefix(self):
        x = np.zeros((1, 4, 7), int)
        x[0, 1, 2:] = 1
        x[0, 2, -1] = 2
        np.testing.assert_array_equal(first(x), [[3, 7, 8]])
