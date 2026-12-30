import numpy as np
from policy import rules, select
import unittest


class Test(unittest.TestCase):
    def test(self):
        h = np.eye(5)[[3, 3, 4, 4] * 64]
        np.testing.assert_array_equal(rules(h)[::2], [[3, 3], [4, 4], [3, 4], [4, 3]])
        np.testing.assert_array_equal(select(np.eye(5), 0), np.arange(5))
        np.testing.assert_array_equal(select(np.eye(5), 1), np.zeros(5))
