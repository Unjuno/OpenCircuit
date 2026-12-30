import unittest
from experiment import metrics, t, masks


class Test(unittest.TestCase):
    def test(self):
        x = metrics(t.tensor([[[1.0, 3.0, 2.0], [4.0, 3.0, 2.0]]]), t.tensor([[1, 2]]))
        self.assertEqual(x[0, :, 0].tolist(), [1, -2])
        self.assertGreater(x[0, 1, 1], x[0, 0, 1])
        for i in (0, 1):
            self.assertEqual(
                (masks(i) > 1).sum((1, 2)).tolist(), [0] + [1] * 8 + [2] * 2
            )
