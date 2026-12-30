import unittest
from run import shuffle, t


class Shuffle(unittest.TestCase):
    def test_pairs(self):
        b = t.arange(128)
        w = b[:, None]
        a, c = shuffle(w, b, 0)
        self.assertTrue(t.equal(a[:, 0], c))
        self.assertTrue(t.equal(c[:64], b[:64]))
        self.assertTrue(t.equal(c.sort().values, b))
        self.assertFalse(t.equal(c, b))

    def test_joint(self):
        b = t.arange(128)
        _, v = shuffle(b[:, None], b, 3, True)
        self.assertTrue(t.equal(v[:64] + 64, v[64:]))
        self.assertTrue(t.equal(v[:16], b[:16]))
