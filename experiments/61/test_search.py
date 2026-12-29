import unittest
import torch
from run import blend, neighbor, metrics


class Test(unittest.TestCase):
    def test(self):
        self.assertEqual(neighbor(7), 4)
        z = torch.tensor([[[1.0, 2.0], [3.0, 1.0]]])
        self.assertTrue(torch.equal(z, blend(z, z, 0.5, 1)))
        r = torch.zeros((1, 18), dtype=torch.long)
        r[0, 16] = 1
        self.assertEqual(metrics(z, r)[0, 0], 1)
