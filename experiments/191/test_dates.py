import unittest
from dates import dates, original, conditions


class Dates(unittest.TestCase):
    def test_factorial(self):
        rows = list(dates(19001))
        self.assertEqual(rows[::6], list(original(19001)))
        for k, (p, y) in enumerate(rows):
            kind, order = conditions[k % 6]
            m, d = p.splitlines()[-1][:5].split("-")
            demos = [line[:5].split("-") for line in p.splitlines()[:-1]]
            self.assertNotIn([m, d], demos)
            self.assertEqual(m in [i for i, j in demos], kind == "visible")
            self.assertEqual(d in [j for i, j in demos], kind == "visible")
            self.assertEqual(y, f" {d}/{m}" if order == "swap" else f" {m}/{d}")
