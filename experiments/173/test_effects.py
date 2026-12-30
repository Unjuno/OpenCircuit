import unittest
import numpy as np
from evaluate import effects


class Gain(unittest.TestCase):
    def test_harm_despite_interaction(self):
        self.assertEqual(effects(np.array([2, 3, 4, 6, 5, 1])), (1, -3))
