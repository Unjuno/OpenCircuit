import unittest
import torch
from run import mask, sensitivity


class Test(unittest.TestCase):
    def test_mask(self):
        x = torch.ones(2, 18, 576)
        y = mask(2)(None, (x,))[0]
        self.assertEqual((x - y).sum(), 256)
        self.assertFalse(y[:, -2:, 128:192].any())

    def test_screen(self):
        w = torch.zeros(2, 9, 17, 17)
        w[0, 1, 16, 0] = 1
        w[1, 1, 16, 12] = 1
        w[1, 2, 16, 16] = 1
        z = sensitivity([w] * 30)
        self.assertEqual(z.sum(), 30)
        self.assertEqual(z.argmax(), 1)
