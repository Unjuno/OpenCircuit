import unittest
import numpy as np
from evaluate import findings


class Test(unittest.TestCase):
    def test_counts(self):
        x = np.zeros((6, 19), bool)
        x[0, [0, 11]] = True
        x[1, [3, 11, 12]] = True
        x[2, 13] = True
        x[3, [11, 7]] = True
        x[4, 15] = True
        result = findings(x)
        self.assertEqual(result["exclusive"], [1, 1, 3, 1])
        self.assertEqual(result["intersection"][2], [1, 1, 3, 0])
        self.assertEqual(result["centered_only"], 1)
        self.assertTrue(result["passes"])
