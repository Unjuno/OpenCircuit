import unittest
from descriptor import describe, t


class Diagonal(unittest.TestCase):
    def test_aligned(self):
        x = t.zeros(1, 1, 36, 36)
        for j in range(32, 36):
            x[0, 0, j, j - 8] = 1
        a = describe(x)[0]
        self.assertEqual(a.tolist()[:4], [1] * 4)
        self.assertAlmostEqual(float(a[4]), 0.8)
        self.assertEqual(float(a[7]), 0.5)
