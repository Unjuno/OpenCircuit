import unittest
import torch
from intervention import replacement


class Norm(unittest.TestCase):
    def test_directions(self):
        x = torch.arange(12.0).reshape(1, 1, 12)

        def apply(mode):
            return replacement(lambda a: 2 * a, mode)(None, (x,), x)

        self.assertTrue(torch.equal(apply("minus"), 0 * x))
        self.assertTrue(torch.equal(apply("plus"), 2 * x))
        self.assertTrue(torch.equal(apply(0), apply(0)))
        self.assertFalse(torch.equal(apply(0), apply(1)))
        self.assertTrue(torch.equal((x - apply(0)).sort().values, x))
