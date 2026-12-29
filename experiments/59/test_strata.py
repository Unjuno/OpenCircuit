import unittest
import numpy as np
from evaluate import draws, interval


class Test(unittest.TestCase):
    def test(self):
        idx = draws(5901)
        self.assertTrue((idx.reshape(-1, 4, 32) // 32 == np.arange(4)[:, None]).all())
        self.assertEqual(interval(np.repeat(np.arange(4), 1024), idx), [1.5, 1.5])
