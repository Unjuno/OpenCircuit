import numpy as np
from evaluate import bounds
import unittest


class Test(unittest.TestCase):
    def test(self):
        a = np.array([0, 1, -3])
        self.assertEqual(bounds(a, np.array([0, -3, 1]), 0, 0), (0.25, 0.75))
        self.assertEqual(bounds(a, a, 0, 0), (1, 0))
        self.assertEqual(bounds(a, a, 1, 0), (0, 1))
