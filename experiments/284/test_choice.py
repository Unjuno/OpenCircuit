import unittest
from run import *


class Test(unittest.TestCase):
    def test(self):
        p = np.array([[[1], [1], [2], [3]]])
        z = np.array([[[-3], [-2], [-1], [0]]])
        q = choose(p, z, [2, 1, 3, 0])
        self.assertEqual([int(a[0]) for a in q.values()], [3, 1, 2])
        h = np.eye(4, dtype=bool)
        a = slot_policy(h, np.zeros(4), np.arange(4), [2, 1, 3, 0])
        self.assertFalse(h[np.arange(4), a].any())
