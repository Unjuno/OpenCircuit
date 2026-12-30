import unittest
from fit import offsets, np


class Offset(unittest.TestCase):
    def test_common_shift(self):
        x = np.arange(4)[None, None, :] + np.array([0, 3, -2, 4])[None, :, None]
        np.testing.assert_allclose(offsets(x), [0, 3, -2, 4])
