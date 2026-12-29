import unittest
import torch as t
from run import change, choose


class Tests(unittest.TestCase):
    def test_mask(self):
        layer = t.nn.Linear(8, 8)
        x = t.arange(48).float().reshape(2, 3, 8)
        z = x.clone()
        z[0, -2:, 2:4] = 0
        y = layer(x)
        ids = t.tensor([1, 5])
        a = change(0, ids, 4)(layer, (x,), y)
        t.testing.assert_close(a, layer(z))
        b = change(0, ids, 4, True)(layer, (x,), y)
        t.testing.assert_close(b - y, (a - y).roll(1, -1))

    def test_rank(self):
        self.assertEqual(choose([3, 2, 1, 0], {0: 1, 1: 3, 2: 3}, 1), 1)
        self.assertEqual(choose([3, 2, 1, 0], {1: -1, 2: 3, 3: -2}, -1), 3)
