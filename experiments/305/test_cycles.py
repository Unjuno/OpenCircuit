from cycles import *
import unittest


class Test(unittest.TestCase):
    def test_data(self):
        a = list(examples())
        self.assertEqual(len(set(r[-2] for r in a)), 76)
        self.assertEqual(sum(r[4] for r in a), 16)
        for _, _, _, s, _, q, y in a:
            self.assertEqual(rule(q, s), y)
        np.testing.assert_equal(encode(cfg["models"][3]), encode(cfg["models"][4]))
