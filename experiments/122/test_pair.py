import unittest
from run import pair, group


class Test(unittest.TestCase):
    def test_order(self):
        a, b = group(list(range(100)), 20, 90)[:2]
        f, r = pair(a, b), pair(b, a)
        self.assertEqual(f[20:], r[20:])
        self.assertEqual(f[30:], a[7:10] + b[7:10])
        self.assertEqual(f[:10], r[10:20])
        self.assertEqual(f[10:20], r[:10])

    def test_rank(self):
        import torch
        from types import SimpleNamespace
        from run import select

        class Fake:
            def model(self, x, use_cache):
                return SimpleNamespace(last_hidden_state=torch.zeros(len(x), 9, 5))

            def lm_head(self, h):
                h[:, :, 3] = 4
                return h

        r = torch.zeros(2, 4, 2, 36, dtype=torch.long)
        r[:, :, :, 17:20] = torch.tensor([[1, 3, 2, 4], [1, 2, 4, 3]])[:, :, None, None]
        y = select(Fake(), r.reshape(-1, 36))
        self.assertEqual(y[:, 17].tolist(), [3] * 4)
