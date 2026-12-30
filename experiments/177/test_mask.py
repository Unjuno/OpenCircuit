import unittest
import torch
from intervention import silence


class Mask(unittest.TestCase):
    def test_all_positions(self):
        layer = torch.nn.Identity()
        x = torch.ones(2, 9, 576)
        h = layer.register_forward_hook(silence)
        self.assertEqual(layer(x).sum(), 0)
        h.remove()
        self.assertEqual(layer(x).sum(), x.numel())
