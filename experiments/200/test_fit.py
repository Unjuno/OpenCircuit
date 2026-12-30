import unittest
from fit import np, decision, metrics


class Policy(unittest.TestCase):
    def test_balance(self):
        x = np.array([[1, 0], [0, 1], [0, 1], [0, 1]])
        self.assertEqual(metrics(x, False)[0], metrics(x, True)[0])

    def test_prediction(self):
        m = {"event": dict(weights=[1], bias=0, threshold=0.5)}
        self.assertEqual(
            decision(np.array([[-1.0], [1.0]]), m, "event").tolist(), [False, True]
        )
