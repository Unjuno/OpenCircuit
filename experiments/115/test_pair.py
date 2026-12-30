import unittest
from prompts import pair


class Test(unittest.TestCase):
    def test_pair(self):
        a, b = pair(list(range(800)), 0, 800)
        self.assertEqual(a[:10], a[-10:])
        self.assertEqual(a[10:], b[10:])
        self.assertTrue(set(b[:20]).isdisjoint(b[20:]))
