import unittest
import numpy as np
from run import opportunity


class Test(unittest.TestCase):
    def test_unique(self):
        a = np.eye(5)
        a[1, 4] = 1
        self.assertEqual(opportunity(a)[1].tolist(), [False] * 3 + [True] * 2)
