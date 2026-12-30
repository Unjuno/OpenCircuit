from types import SimpleNamespace as NS
import unittest, torch as t
from run import paths


class Tiny:
    def __init__(self):
        self.layers = [NS(attention=NS(dense=t.nn.Identity())) for _ in range(5)]
        self.embed_out = t.nn.Identity()
        self.gpt_neox = self

    def __call__(self, x, use_cache):
        a = t.ones(*x.shape, 128)
        u = self.layers[3].attention.dense(a)
        v = self.layers[4].attention.dense(a * u[:, :, 32:33])
        return NS(last_hidden_state=v)


class Test(unittest.TestCase):
    def test_nonadditive(self):
        m = Tiny()
        z, r = paths([m, Tiny(), Tiny()], t.ones(1, 7))
        self.assertEqual(z[0, 7, 64], 2)
        self.assertEqual(z[0, 8, 64], 1.5)
        self.assertGreater(r.item(), 0)
        self.assertFalse(any(l.attention.dense._forward_pre_hooks for l in m.layers))
