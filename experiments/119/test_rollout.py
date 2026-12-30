import unittest
from unittest.mock import patch
import torch as t
import run


class Test(unittest.TestCase):
    def test_branch(self):
        def bank(model, x):
            def step(n):
                return t.nn.functional.one_hot((x[:, -1:] + n) % 7, 7)

            return [None, None, None, step(1), step(2)]

        with patch.object(run, "paths", bank):
            y = run.rollout(None, t.zeros(2, 20, dtype=t.long), t.tensor([False, True]))
        self.assertEqual(y.tolist(), [[1, 2, 3], [2, 4, 6]])
