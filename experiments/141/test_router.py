import unittest
from router import np, route, select


class Test(unittest.TestCase):
    def test_permutation(self):
        x = np.random.default_rng(4).normal(size=(36, 5, 8))
        m = select(x, x, x, [3, 4, 5, 6, 7])
        self.assertTrue(np.array_equal(route(x, m, -0.05), route(x[:, ::-1], m, -0.05)))
        self.assertTrue((route(x, m, 2) == 1).all())
