import unittest
import numpy as np
import torch
from intervention import mask


class Test(unittest.TestCase):
    def test_position_and_head(self):
        x = torch.ones(1, 22, 576)
        (y,) = mask(168)(None, (x,))
        self.assertEqual((y == 0).sum().item(), 192)
        self.assertTrue((y[:, -3:, 384:448] == 0).all())
        self.assertTrue(x.all())
