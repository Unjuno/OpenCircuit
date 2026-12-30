import unittest
from evaluate import ceiling, np


class Bounds(unittest.TestCase):
    def test_switch_not_fixed(self):
        x = np.zeros((2, 6, 3), bool)
        x[0, 0, 0] = True
        x[0, 3, 1:] = True
        x[1, 3:5] = True
        r = ceiling(x)
        self.assertEqual(
            (r["new"], r["beyond_controls"], r["expanded_token"]), (1, 0, 2)
        )
