from sampling import recurring, select
import unittest


class Test(unittest.TestCase):
    def test(self):
        a = list(range(32))
        self.assertFalse(recurring(a))
        a[-2:] = a[26:28]
        self.assertTrue(recurring(a))
        a[-2:] = a[27:29]
        self.assertFalse(recurring(a))
        a[-2:] = a[:2]
        seq = a + [31, 32] + list(range(34))
        self.assertEqual(select(seq, set(), 1), [seq[:34], seq[34:]])
