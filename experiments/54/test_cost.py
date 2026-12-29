import unittest
import numpy as np
from evaluate import cost


class Test(unittest.TestCase):
    def test(self):
        q = np.array([0, 0, 1, 2, 4])
        self.assertEqual(cost(q, 2)[:2], (1, 3))
        self.assertEqual(cost(q, 8)[:2], (1, 5))
        self.assertEqual(cost(q, 10)[:2], (5, 5))
