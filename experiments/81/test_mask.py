import unittest
import torch as t
from mask import last


class Test(unittest.TestCase):
    def test_only_one(self):
        x = t.tensor([[0.0, 2.0, 1.0], [0.0, 2.0, 1.0]])
        self.assertEqual(last(x, t.tensor([1, 2])).tolist(), [2, 1])
        self.assertEqual(x.argmax(1).tolist(), [1, 1])
