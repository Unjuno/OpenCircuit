from intervention import zero_output
import torch
import unittest


class Test(unittest.TestCase):
    def test_positions(self):
        x = torch.ones(2, 22, 576)
        y = zero_output(None, None, x)
        self.assertTrue(x.all())
        self.assertTrue(y[:, :19].all())
        self.assertFalse(y[:, 19:].any())
