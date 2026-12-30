import unittest
from bridge import t, project, shift


class Bridge(unittest.TestCase):
    def test_partial(self):
        a = t.tensor([[0.2, 0.8]] * 2, dtype=t.double).log()
        b = t.tensor([[0.3, 0.1, 0.6]] * 2, dtype=t.double).log()
        idx = t.tensor([[1], [2]])
        valid = t.tensor([True, False])
        p, m = project(a, b, idx, valid)
        t.testing.assert_close(
            p.exp(), t.tensor([[0.08, 0.92], [0.2, 0.8]], dtype=t.double)
        )
        d = shift(a, b, b + 1, idx, valid)
        self.assertEqual(d.tolist(), [[0, -0.5], [0, 0]])

    def test_padding(self):
        from intervention import remove_head

        x = t.ones(2, 4, 128)
        y = remove_head(1, t.tensor([1, 3]))(None, (x,))[0]
        self.assertEqual(y.sum(), x.numel() - 64)
        self.assertEqual(y[0, 1, 32:64].sum(), 0)
        self.assertEqual(y[0, 3].sum(), 128)
