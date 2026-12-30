import unittest
import numpy as np
from run import choices


class Test(unittest.TestCase):
    def test(self):
        scores = np.array(
            [[0, 0, 0, 0, 0, 0, 0, 0, 0, 0], [1, 0, 0, 0, 0, 0, 0, 2, 0.9, 1]]
        )
        np.testing.assert_array_equal(choices(scores), [[0, 0, 3, 3], [0, 3, 4, 3]])
