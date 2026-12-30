import unittest
from run import t, scales, transform, select, np


class Head(unittest.TestCase):
    def test_index(self):
        z = scales(19, 0)
        x = t.ones(1, 1, 576)
        y = transform(z[2])(None, (x,))[0]
        self.assertTrue((y[:, :, 64:128] == 0).all())
        self.assertEqual(y.sum(), 512)
        a = np.zeros((30, 9))
        a[2, 1] = -9
        self.assertEqual(select(a)[1], [19, 2])
