import unittest
from evaluate import summarize
import numpy as np


class Test(unittest.TestCase):
    def test_union(self):
        a = np.zeros((4, 15), bool)
        a[0, [3, 6]] = True
        a[1, [3, 7]] = True
        a[2, [1, 6]] = True
        a[3, 2] = True
        self.assertEqual(
            summarize(a),
            dict(
                eligible=2,
                exclusive=2,
                beyond_controls=1,
                duplicate_exclusive=1,
                oracle=4,
                control_oracle=2,
            ),
        )
