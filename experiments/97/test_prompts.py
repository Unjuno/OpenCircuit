import unittest
from prompts import matched


class Test(unittest.TestCase):
    def test_shared(self):
        x, y = matched(list(range(600)), 0, 600)
        self.assertEqual(x[10:], y[10:])
        self.assertNotEqual(x[7], y[7])
        self.assertEqual(x[:10], x[-10:])
        self.assertLess(max(x + y), 300)
