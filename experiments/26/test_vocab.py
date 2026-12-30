import unittest
import numpy as np
from run import fresh


class Test(unittest.TestCase):
    def test_layout(self):
        rows = fresh()
        self.assertEqual(len(np.unique(rows[:, :17], axis=0)), 2048)
        np.testing.assert_array_equal(rows[::2, 17:], rows[::2, 2:4])
        np.testing.assert_array_equal(rows[1::2, 17:], rows[1::2, 12:14])
