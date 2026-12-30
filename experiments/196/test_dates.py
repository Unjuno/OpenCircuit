from dates import dates
import unittest


class Paired(unittest.TestCase):
    def test_invariance(self):
        data = list(dates(19601))
        self.assertEqual(len(set(data)), 720)
        for i in range(0, 720, 3):
            g = data[i : i + 3]
            self.assertEqual(len({q[:-8] for q, y in g}), 1)
            self.assertEqual(len({y[:4] for q, y in g}), 1)
            self.assertEqual(len({y[-2:] for q, y in g}), 3)
            for q, y in g:
                self.assertNotIn(y, q)
