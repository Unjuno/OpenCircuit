from run import np, compare
import unittest


class Test(unittest.TestCase):
    def test(self):
        a = np.array([["x", "x"], ["x", "y"], ["y", "x"]])
        b = np.array([["x", "z"], ["x", "y"], ["y", "y"]])
        np.testing.assert_equal(compare(a, b).sum(0), [1, 1, 1, 1, 2, 1, 1])
