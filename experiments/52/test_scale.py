import unittest
import torch as t
from run import scale_input


class Test(unittest.TestCase):
    def test(self):
        x = t.ones(2, 18, 128)
        y = scale_input(x, 1, 32, 0.5)
        self.assertTrue((y[:, -2:, 32:64] == 1.5).all())
        self.assertEqual((y - x).sum().item(), 64)
        self.assertTrue(t.equal(x, scale_input(x, 1, 32, 0)))
