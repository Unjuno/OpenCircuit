import unittest
from run import decompose, np


class Test(unittest.TestCase):
    def test_union(self):
        h = np.array([[0, 0, 1], [1, 0, 0], [0, 1, 1]], bool)
        np.testing.assert_equal(
            decompose(*h.T), [[0, 1, 1, 0], [1, 0, 0, 1], [1, 1, 0, 0]]
        )
