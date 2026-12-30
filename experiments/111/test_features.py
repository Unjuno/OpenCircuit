import unittest
import torch as t
from intervention import donor_features


class Test(unittest.TestCase):
    def test_agreement(self):
        x = t.tensor([[2.0, 0.0]], dtype=t.double).log_softmax(-1)
        y = x.flip(-1)
        self.assertAlmostEqual(donor_features(x, x)[2].item(), 0)
        self.assertFalse(donor_features(x, y)[1].item())
        self.assertGreater(donor_features(x, y)[2].item(), 0)
        t.testing.assert_close(donor_features(x, y)[2], donor_features(y, x)[2])
