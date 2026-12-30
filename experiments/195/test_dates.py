from dates import dates, development
import unittest


class Reserved(unittest.TestCase):
    def test_split(self):
        rows = list(dates(19501))
        ids = [p.splitlines()[-1] for p, y in rows]
        self.assertEqual(len(set(ids)), 72)
        self.assertEqual(len(set(rows)), 288)
        self.assertFalse(set(ids) & {p.splitlines()[-1] for p, y in development(19001)})
        for p, y in rows:
            self.assertNotIn(y, p)
            self.assertEqual(ids.count(p.splitlines()[-1]), 4)
