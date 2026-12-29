import numpy as np
import unittest
from evaluate import contrast


class Test(unittest.TestCase):
    def test(self):
        high = np.arange(16) < 4
        self.assertEqual(contrast(high.astype(int), high), 1)
        self.assertEqual(contrast(np.ones(16), high), 0)
