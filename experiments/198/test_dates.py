from dates import dates
import unittest


class Fresh(unittest.TestCase):
    def test_tables(self):
        prior = {q[:-8] for q, y in dates(19601, 240)}
        rows = list(dates(19801))
        tables = {q[:-8] for q, y in rows}
        self.assertEqual(len(rows), 1440)
        self.assertEqual(len(tables), 480)
        self.assertFalse(prior & tables)
        for i in range(0, 1440, 3):
            self.assertEqual(len({y[-2:] for _, y in rows[i : i + 3]}), 3)
