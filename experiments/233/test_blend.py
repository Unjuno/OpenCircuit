from run import blend, t
import unittest


class Blend(unittest.TestCase):
    def test_half(self):
        a = t.tensor([1.0, 3.0])
        b = t.tensor([5.0, 7.0])
        self.assertEqual(blend(a, b, None).tolist(), [3.0, 5.0])
        self.assertEqual(blend(a, b, [1, 0]).tolist(), [4.0, 4.0])
        self.assertEqual(a.tolist(), [1.0, 3.0])
