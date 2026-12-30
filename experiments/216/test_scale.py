import unittest
from run import t, scale, candidates


class Test(unittest.TestCase):
    def test_hook(self):
        x = t.ones(2, 3, 128)
        y = scale(2, -1)(None, (x,))[0]
        self.assertEqual((y < 0).sum(), 64)
        self.assertTrue((y[:, -1, 64:96] == -1).all())
        self.assertTrue((x == 1).all())
        self.assertEqual(len(set(candidates())), 71)
