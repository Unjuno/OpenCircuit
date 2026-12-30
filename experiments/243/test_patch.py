from run import patch, t
from types import SimpleNamespace
import unittest


class Patch(unittest.TestCase):
    def test_last(self):
        x = t.zeros((2, 3, 4, 5))
        c = SimpleNamespace(key_cache=[x.clone()], value_cache=[x.clone()])
        states = [[[x[:, :, -1:] + i], [x[:, :, -1:] + 2 * i]] for i in [0, 1]]
        for k, v in [(1, 0), (0, 1), (1, 1), (0, 0)]:
            patch(c, states, k, v)
            self.assertTrue((c.key_cache[0][:, :, -1] == k).all())
            self.assertTrue((c.value_cache[0][:, :, -1] == 2 * v).all())
            self.assertEqual(c.key_cache[0][:, :, :-1].abs().sum(), 0)
            self.assertEqual(c.value_cache[0][:, :, :-1].abs().sum(), 0)
