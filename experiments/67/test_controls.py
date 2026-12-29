import unittest
import torch as t
from run import controls


class Test(unittest.TestCase):
    def test(self):
        a = t.tensor([[1.0, -1.0, 1.0, -1.0]])
        b = t.tensor([[1.0, 1.0, -1.0, -1.0]])
        z = t.zeros_like(a)
        t.testing.assert_close(
            controls(a, b, z), t.tensor([[1.0, 1.0, 0.0]], dtype=t.double)
        )
        t.testing.assert_close(controls(a + 5, -a, z), t.ones(1, 3, dtype=t.double))
