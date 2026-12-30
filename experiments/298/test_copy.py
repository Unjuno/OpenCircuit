import unittest
from run import copy_rule, np


class Test(unittest.TestCase):
    def test(self):
        x = np.array([[1, 2, 1], [2, 3, 4], [3, 2, 1]])
        np.testing.assert_equal(copy_rule(x, np.array([2, 1, 1])), [True, False, True])
