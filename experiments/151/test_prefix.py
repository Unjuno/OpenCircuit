from run import report
import unittest


class Test(unittest.TestCase):
    def test_monotonic(self):
        rows = report()["results.csv"].splitlines()[1:]
        totals = [list(map(int, r.split(","))) for r in rows]
        for _, base, whole, _ in totals:
            self.assertGreaterEqual(whole, base)
        for i in (1, 2):
            self.assertGreaterEqual(totals[0][i], totals[1][i])
            self.assertGreaterEqual(totals[1][i], totals[2][i])
