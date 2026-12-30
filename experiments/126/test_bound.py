import unittest
from run import bound, np


class Test(unittest.TestCase):
    def test_combination(self):
        self.assertAlmostEqual(bound(np.array([[0, 0], [1, -3], [-3, 1]])), 1)

    def test_impossible(self):
        self.assertAlmostEqual(bound(np.array([[0, 0], [1, 2]])), -1)
