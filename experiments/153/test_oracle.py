from run import oracle, np
import unittest


class Test(unittest.TestCase):
    def test_scope(self):
        a, b = oracle(np.array([[[0, 4], [4, 0]]]))
        self.assertEqual((a.item(), b.item()), (2, 0))
