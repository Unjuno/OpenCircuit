import unittest
import numpy as np
from evaluate import switch


class Test(unittest.TestCase):
    def test(self):
        np.testing.assert_array_equal(
            switch(
                np.array([1, 6, 5]),
                np.array([True, False, True]),
                np.array([0.1, 1, 0]),
            ),
            [7, 6, 5],
        )
