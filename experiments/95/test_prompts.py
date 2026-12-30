import unittest
from prompts import matched


class Test(unittest.TestCase):
    def test_match(self):
        x, y = matched(list(range(1000)), 0, 500)
        self.assertEqual(len(x), 23)
        self.assertEqual(x[10:], y[10:])
        self.assertEqual(y[:10], y[-10:])
        self.assertTrue(set(x[:10]).isdisjoint(y))
