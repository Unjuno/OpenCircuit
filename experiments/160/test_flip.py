import unittest, itertools
from run import pvalue, np


class Test(unittest.TestCase):
    def test_brute(self):
        for x in [np.zeros(4), np.arange(5), np.array([1, -3, 4.0, -1])]:
            brute = np.mean(
                [
                    abs(x @ s) >= abs(x.sum())
                    for s in itertools.product([-1, 1], repeat=len(x))
                ]
            )
            self.assertAlmostEqual(brute, pvalue(x))
