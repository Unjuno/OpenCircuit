import numpy as np
import unittest
from policy import menus


class Test(unittest.TestCase):
    def test(self):
        h = np.eye(7, dtype=bool)[[5, 5, 5, 1, 4, 4, 6, 6]]
        fixed, all_paths, _ = menus(h)
        np.testing.assert_array_equal(fixed, [0, 4])
        np.testing.assert_array_equal(all_paths, [5, 4])
