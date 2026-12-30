import unittest
import numpy as np
from evaluate import gate


class TestGate(unittest.TestCase):
    def test_calibration(self):
        x = np.zeros((12, 8, 2))
        x[4:, :, 0] = 10
        cut, d = gate(x)
        self.assertEqual(cut, 0)
        self.assertTrue(d[:, :, 0].all())
        self.assertFalse(d[:, :, 1].any())
