import unittest
from run import subsets


class Test(unittest.TestCase):
    def test_grid(self):
        m = dict(paths=[3, 4, 5, 6, 7])
        self.assertEqual([len(subsets(m, k)) for k in range(6)], [1, 5, 10, 10, 5, 1])
        self.assertEqual(subsets(m, 5), [m])
