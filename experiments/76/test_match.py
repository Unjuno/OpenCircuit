import numpy as np
import unittest
from evaluate import changes


class Test(unittest.TestCase):
    def test(self):
        a = np.zeros((3, 2, 2, 2))
        a[1, 1, 1, :] = 1
        a[2, 0, 0, 0] = 1
        q, p = changes(a, a.all(3))
        np.testing.assert_array_equal(q, [0, 0.5, -0.25])
        np.testing.assert_array_equal(p, [0, 0.5, 0])
