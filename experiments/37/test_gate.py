import numpy as np
import unittest
from evaluate import choose, paired, tune


class Tests(unittest.TestCase):
    def test(self):
        p = np.eye(5)[[0, 4]]
        self.assertTrue(paired(p, choose(p, 4, 0))[0])
        self.assertFalse(paired(p, choose(p, 3, 0))[0])
        self.assertEqual(tune(p, p, 4, [0, 0.1, 1]), 0.1)
        self.assertEqual(tune(p, p, 3, [0, 0.1, 1]), 1)
