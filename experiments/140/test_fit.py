from fit import changed, np, fit, route, load
import unittest


class Test(unittest.TestCase):
    def test_train(self):
        m = fit()
        x = load("../134/dev.csv")
        self.assertEqual(m["train"], changed(x).sum())
        self.assertTrue(np.array_equal(route(x, m, 0), route(x[:, ::-1], m, 0)))
