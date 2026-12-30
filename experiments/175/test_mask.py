import unittest
import torch
from prompts import remove_head


class Regions(unittest.TestCase):
    def test_partition(self):
        for n in [1, 7, 9]:
            x = torch.ones(2, n, 128)

            def delta(region):
                return x - remove_head(1, region)(None, (x,))[0]

            early = delta(slice(None, -1))
            last = delta(slice(-1, None))
            self.assertEqual(early.sum(), 64 * (n - 1))
            self.assertEqual(last.sum(), 64)
            self.assertTrue(torch.equal(early + last, delta(slice(None))))
            self.assertTrue(last[:, -1, 32:64].all())
            self.assertTrue(x.all())
