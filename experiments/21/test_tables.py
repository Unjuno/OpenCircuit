import unittest
import numpy as np
from tables import data


class Test(unittest.TestCase):
    def test_queries(self):
        x = data()
        self.assertTrue(np.array_equal(x[::2, :15], x[1::2, :15]))
        self.assertTrue((x[::2, 15] == x[::2, 0]).all())
        self.assertTrue((x[1::2, 15] == x[1::2, 10]).all())
        self.assertTrue((x[::2, 17:] != x[1::2, 17:]).all())
        self.assertEqual(len(np.unique(x[:, :17], axis=0)), 1536)
