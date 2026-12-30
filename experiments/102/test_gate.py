import unittest
import numpy as np
from evaluate import select


class Test(unittest.TestCase):
    def test_shared_fallback(self):
        a = np.zeros((1, 1, 5, 21))
        a[..., 0] = [2, 0, 1, 1, 0]
        a[..., 9] = 3
        a[..., 13] = 5
        p, h = select(a, 1)
        np.testing.assert_equal(h.flatten(), [True, False])
        np.testing.assert_equal(p["response"][0, 0, :, 0], [5, 3])
        np.testing.assert_equal(p["context"][0, 0, :, 0], [0, 3])
