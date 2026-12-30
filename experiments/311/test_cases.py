from cycles import *
import unittest


class Test(unittest.TestCase):
    def test_data(self):
        self.assertEqual(len(set(cases(4))), 35)
        for q, y in cases(4):
            self.assertTrue(np.all(np.diff(list(map(int, (q + y).split(",")))) == 3))
        self.assertEqual(*[encode(m, 4) for m in cfg["models"][3:]])
