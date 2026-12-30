import unittest
from run import pair, group


class Test(unittest.TestCase):
    def test_order(self):
        a, b = group(list(range(100)), 20, 90)[:2]
        f, r = pair(a, b), pair(b, a)
        self.assertEqual(f[20:], r[20:])
        self.assertEqual(f[30:], a[7:10] + b[7:10])
        self.assertEqual(f[:10], r[10:20])
        self.assertEqual(f[10:20], r[:10])
