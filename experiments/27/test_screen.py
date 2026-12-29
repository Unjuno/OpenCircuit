import unittest
from evaluate import paired, select
import numpy as np


class Test(unittest.TestCase):
    def test_tie_and_pair(self):
        x = np.zeros((8, 11), bool)
        x[0, 3] = True
        self.assertEqual(select(paired(x)), 7)
        x[1, 3] = True
        self.assertEqual(select(paired(x)), 3)
