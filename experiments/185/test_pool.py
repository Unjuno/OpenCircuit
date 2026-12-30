import unittest
from pools import fit, np


class Pool(unittest.TestCase):
    def test_dominance(self):
        self.assertGreater(fit(np.array([[0.9, 0.1], [0.8, 0.2]]))[0], 0.999)
        np.testing.assert_allclose(fit(np.ones((5, 2))), [0.5, 0.5])
