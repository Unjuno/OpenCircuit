import unittest
import numpy as np
from evaluate import predict


class Test(unittest.TestCase):
    def test_features_only(self):
        x = np.zeros((20, 9))
        x[:, 4] = x[:, 0] = np.arange(20) - 9.5
        pred, base, _ = predict(x, np.array([[-1, 0, 0], [1, 0, 0]]))
        self.assertEqual(base, 0)
        self.assertTrue(pred[0] < 0 < pred[1])
