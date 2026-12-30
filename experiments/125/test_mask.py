import unittest
import torch
from prompts import mask


class Test(unittest.TestCase):
    def test_slice(self):
        x = torch.ones(1, 9, 576)
        y = mask(3, 6)(None, (x,))[0]
        self.assertEqual(y[:, -3:, 384:448].sum(), 0)
        self.assertEqual((x - y).sum(), 192)
