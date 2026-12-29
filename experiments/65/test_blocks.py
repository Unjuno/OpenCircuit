import numpy as np
import unittest
from scipy.stats import spearmanr
from evaluate import test_rank as rank_test


class Test(unittest.TestCase):
    def test_blocks(self):
        rng = np.random.default_rng(0)
        x = rng.integers(100, size=256)
        y = rng.integers(100, size=256)
        r, p = rank_test(x, y, rng)
        self.assertAlmostEqual(r, spearmanr(x, y).statistic)
        self.assertLess(rank_test(x, x, rng)[1], 0.05 / 6)
        self.assertEqual(rank_test(x, -x, rng)[1], 1)
