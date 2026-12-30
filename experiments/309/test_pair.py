import unittest
from cycles import *


class Test(unittest.TestCase):
    def test_pairs(self):
        old = set(np.random.default_rng(30601).permutation(np.arange(10, 75))[:16])
        self.assertEqual(len(set(cases(4))), 24)
        for (q, y), (r, z) in zip(cases(4), cases(6)):
            self.assertNotIn(int(q.split(",")[0]), old)
            self.assertTrue(r.endswith(q))
            self.assertEqual(y, z)
            self.assertTrue(np.all(np.diff(list(map(int, (r + z).split(",")))) == 3))
        for n in [4, 6]:
            self.assertEqual(*[encode(m, n) for m in cfg["models"][3:]])
