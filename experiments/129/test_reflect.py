from run import reflect, hits, np
import unittest


class Test(unittest.TestCase):
    def test_direction(self):
        x = np.array([[[0, 1, 0, 3], [0, 0, 0, 0]]])
        self.assertEqual(reflect(x)[0, 0, 0], -1)
        self.assertFalse(hits(reflect(x))[0, 0])
