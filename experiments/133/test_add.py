from evaluate import additive, np
import unittest


class Test(unittest.TestCase):
    def test_deltas(self):
        x = np.array([[[4, 3, 2, 4, 5, 3, 3, 3]]])
        self.assertEqual(additive(x).item(), 6)
