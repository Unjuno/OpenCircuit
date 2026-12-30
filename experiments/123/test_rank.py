import unittest
import numpy as np
from evaluate import margins


class Test(unittest.TestCase):
    def test_shared(self):
        x = np.array([[[2, 3], [0, 6], [1, 0], [1, 9]]])
        self.assertEqual(margins(x).tolist(), [[1, 3]])
