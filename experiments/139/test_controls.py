import unittest
from evaluate import controls, np


class Test(unittest.TestCase):
    def test_expectation(self):
        h = np.array([[0, 1, 0, 1, 1], [0, 0, 0, 1, 0], [0, 1, 0, 0, 0]])
        u, t, s = controls(
            h, np.array([[0, 0], [1, 1], [1, 0]], bool), np.array([1, 3, 1]), 0.5
        )
        self.assertEqual(u.tolist(), [1, 0.5, 0])
        self.assertEqual(t.tolist(), [1, 0.25, 0.5])
        self.assertEqual(s.tolist(), [1, 0.5, 1])
