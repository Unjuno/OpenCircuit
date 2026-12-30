import numpy as np
import unittest
from policy import switch, features, train


class Test(unittest.TestCase):
    def test_abstain(self):
        p = np.array([[2, 2, 0, 1]])
        g = np.array([[1, 0.2, 0.2]])
        self.assertEqual(switch(p, g, 0.2)[0], 0)
        self.assertEqual(switch(p, g, 0)[0], 2)

    def test_permute(self):
        x = np.random.default_rng(22).normal(size=(2, 4, 3))
        np.testing.assert_allclose(features(x)[0], features(x[:, :, ::-1])[0])

    def test_single_class(self):
        x = np.zeros((2048, 4, 3))
        x[:, 1:, 1] = 1
        out, stats = train(x, np.zeros(1280))
        self.assertEqual(stats["threshold"], 1)
        self.assertEqual(out.shape, (768, 8))
        self.assertTrue((out[:, 0] == 0).all())
