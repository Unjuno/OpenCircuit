import unittest
from dates import dates, variants, factorial


class Exchange(unittest.TestCase):
    def test_pairs(self):
        rows = list(dates(19001))
        for k, (q, y) in enumerate(list(factorial(19001))[4::6]):
            m, d, t, _, _ = variants(q)
            for j, (p, z) in enumerate(rows[2 * k : 2 * k + 2]):
                new, days, target, _, _ = variants(p)
                self.assertEqual((y, d, t, sorted(m)), (z, days, target, sorted(new)))
                self.assertEqual(new[t] == m[t], j == 1)
                self.assertEqual(p.splitlines()[-1], q.splitlines()[-1])
                self.assertNotIn(z, p)
