import unittest
from unittest.mock import patch
import torch as t
import run


class TestRollout(unittest.TestCase):
    def test_generated_prefix(self):
        seen = []

        def next_token(model, x):
            seen.append(x.shape[1])
            return [t.nn.functional.one_hot((x[:, -1:] + 1) % 5, 5)]

        with patch.object(run, "paths", next_token):
            out = run.rollout(None, t.zeros(2, 20, dtype=t.long))
        self.assertEqual(seen, [20, 21, 22])
        self.assertEqual(out.tolist(), [[1, 2, 3], [1, 2, 3]])

    def test_mask(self):
        x = t.ones(1, 22, 576)
        (y,) = run.mask(3)(None, [x])
        self.assertEqual((y == 0).sum().item(), 192)
        self.assertTrue((y[:, -3:, 384:448] == 0).all())
        self.assertTrue(x.all())
