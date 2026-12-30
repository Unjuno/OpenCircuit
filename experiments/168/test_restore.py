import unittest
from run import np, restore


class Test(unittest.TestCase):
    def test_separate(self):
        p = np.full((1, 13), 0.5)
        p[:, 3:8] = 0.1
        p[:, 8:] = 0.9
        np.testing.assert_allclose(
            np.exp(-restore(p, np.ones(13) / 13)), [[0.5, 4.5 / 13, 8.5 / 13, 0.5]]
        )
