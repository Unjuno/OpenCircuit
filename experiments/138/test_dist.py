from run import dist, np
import unittest


class Test(unittest.TestCase):
    def test_choice(self):
        np.testing.assert_allclose(dist([[1], [-1, 0]], 1), [0.25, 0.25, 0.5])
        np.testing.assert_allclose(dist([[1], [-1, 0]], 2), [0, 0, 0.5, 0.5, 0])
