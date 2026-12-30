import unittest
from evaluate import assignment, np


class Null(unittest.TestCase):
    def test_constant_and_perfect(self):
        p = np.array([[[1, 1], [1, 2], [1, 3]]])
        h, n = assignment(p, np.array([[1, 2, 3]]))
        np.testing.assert_allclose(h - n, [[0, 2 / 3]])
