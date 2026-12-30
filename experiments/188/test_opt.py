import unittest
from run import solve, gap, np


class Opt(unittest.TestCase):
    def test_vertex(self):
        p = np.array([[0.1, 0.9], [0.3, 0.6]])
        w, *_ = solve(p, 100)
        self.assertLess(gap(p, w), 1e-6)
        self.assertAlmostEqual(w[1], 1)
