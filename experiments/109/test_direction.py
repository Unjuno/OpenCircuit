import torch as t
import unittest
from intervention import decompose


class Test(unittest.TestCase):
    def test_identity(self):
        x = t.tensor([[0.0, 1.0, -1.0]], dtype=t.float64)
        d = x.flip(1)
        s, k = decompose(x, d, t.tensor([1]))
        self.assertTrue((k >= 0).all())
        t.testing.assert_close(s - k, ((x + d).log_softmax(1) - x.log_softmax(1))[:, 1])
        h = 1e-5
        t.testing.assert_close(
            s, ((x + h * d).log_softmax(1) - (x - h * d).log_softmax(1))[:, 1] / (2 * h)
        )
