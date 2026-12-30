import unittest
import numpy as np
from evaluate import choose


class Test(unittest.TestCase):
    def test_priority(self):
        d = np.ones((2, 8))
        self.assertEqual(choose(d), 1)
        d[:, 3] = 2
        self.assertEqual(choose(d), 3)
        d[:, 3] = [100, -1]
        self.assertEqual(choose(d), 1)
