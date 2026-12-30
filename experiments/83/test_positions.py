import unittest
import numpy as np
from evaluate import decompose


class Test(unittest.TestCase):
    def test_categories(self):
        x = np.array([[0, 1], [1, 0], [0, 0], [0, 1], [1, 1]], bool)
        self.assertEqual(decompose(x, np.ones_like(x)), [2, 1, 1])
        self.assertEqual(decompose(x, x), [0, 0, 0])
