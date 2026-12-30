import unittest
import torch
from intervention import remove_head


class Last(unittest.TestCase):
    def test_final(self):
        x = torch.ones(2, 38, 128)
        for h in range(4):
            y = remove_head(h)(None, (x,))[0]
            self.assertTrue(y[:, :-1].all())
            self.assertEqual(y[:, -1].sum(), 192)
            self.assertEqual(y[:, -1, h * 32 : h * 32 + 32].sum(), 0)
