import unittest
from prompts import matched


class Test(unittest.TestCase):
    def test_shared(self):
        ids = list(range(700))
        ids[400] = 307
        a, b, c = matched(ids, 0, 600)
        self.assertEqual(a[10:], b[10:])
        self.assertEqual(b[:20], c[:20])
        self.assertEqual(c[20:], c[7:10])
        self.assertEqual(c[20], 401)
        self.assertEqual(a[20:], a[7:10])
