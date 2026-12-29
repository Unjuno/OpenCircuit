import numpy as np, unittest
from evaluate import predict
from run import adjust


class Correction(unittest.TestCase):
    def test_recover(self):
        reference = np.zeros((512, 4))
        effect = np.tile(np.eye(4), (640, 1))
        self.assertTrue((adjust(reference, effect, True) == 0).all())
        self.assertTrue((adjust(reference, effect, False) != 0).any())
        self.assertEqual(len(predict(reference, effect)), 12)

    def test_test_rows_do_not_change_calibration(self):
        p = np.random.default_rng(3).random((2560, 4))
        other = p.copy()
        other[-1] = 0
        self.assertTrue(
            np.array_equal(
                adjust(p[:512], p, True)[:-1], adjust(p[:512], other, True)[:-1]
            )
        )
