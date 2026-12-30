import unittest
from run import pvalue, np


class Sign(unittest.TestCase):
    def test_exact(self):
        self.assertEqual(pvalue(np.ones(4)), 2 / 16)
        self.assertEqual(pvalue(np.zeros(4)), 1)
