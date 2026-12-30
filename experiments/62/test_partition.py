import unittest
import torch as t
from run import predict


class Test(unittest.TestCase):
    def test(self):
        a, b, z = t.randn(
            (3, 5, 2, 17), generator=t.Generator().manual_seed(62), dtype=t.float64
        )

        def logp(v):
            return v[:, 0].log_softmax(-1)

        actual = logp(a + b - z) - logp(a) - logp(b) + logp(z)
        t.testing.assert_close(actual, predict(a, b, z)[:, None].expand_as(actual))
