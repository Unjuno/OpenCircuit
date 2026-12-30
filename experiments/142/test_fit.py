from fit import loss, grad, np
import unittest


class Test(unittest.TestCase):
    def test_gradient(self):
        x = np.random.default_rng(1).normal(size=(7, 5, 3))
        w = np.ones(3)
        approx = [(loss(x, w + d) - loss(x, w - d)) / 2e-6 for d in np.eye(3) * 1e-6]
        np.testing.assert_allclose(grad(x, w), approx, atol=1e-8)
