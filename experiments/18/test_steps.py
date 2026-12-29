import unittest
import numpy as np
from run import count


class TestSteps(unittest.TestCase):
    def test_disjoint(self):
        h = np.zeros((3, 7), bool)
        h[0, 3] = h[1, 4] = h[2, 2] = True
        same = np.ones((3, 4), bool)
        same[0, 0] = same[2, 1] = False
        self.assertEqual(count(h, same), [1, 1, 1, 1, 1])
        h[0, 4] = True
        with self.assertRaises(AssertionError):
            count(h, same)
