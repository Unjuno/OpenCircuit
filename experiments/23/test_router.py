import unittest
import numpy as np
from tables import crossed
from evaluate import paired, select, tune, A


class Router(unittest.TestCase):
    def test_cross(self):
        x = crossed().reshape(512, 4, 2, 19)
        self.assertTrue((x[:, :, :, 17:] == x[:, :1, :, 17:]).all())
        self.assertTrue((x[:, :, 0, :15] == x[:, :, 1, :15]).all())
        self.assertTrue((x[:, 0, :, 4] != x[:, 1, :, 4]).all())
        self.assertTrue((x[:, 0, :, 1] != x[:, 2, :, 1]).all())
        self.assertEqual(len(np.unique(x.reshape(-1, 19)[:, :17], axis=0)), 4096)

    def test_paired(self):
        h = np.ones((8, 7), bool)
        h[3, 2] = False
        s = np.zeros((8, 4))
        s[3, 3] = 0.01
        self.assertEqual(paired(h, select(s, A, 0)).sum(), 4)
        self.assertEqual(paired(h, select(s, A[:3], 0)).sum(), 3)
        self.assertEqual(tune(h, s, A), 0.005)
        self.assertEqual(tune(h, s, A[:3]), 1)
