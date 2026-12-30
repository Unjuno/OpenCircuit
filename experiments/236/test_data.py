from addition import fresh, prior, examples, key
import unittest


class Test(unittest.TestCase):
    def test_separation(self):
        seen = set()
        for rows, n in [
            (prior(), 320),
            (examples("train"), 96),
            (examples("val"), 128),
            (fresh(), 320),
        ]:
            rows = list(rows)
            self.assertEqual(len(rows), n)
            self.assertEqual(sum(c for q, y, c in rows), n // 2)
            for q, y, c in rows:
                self.assertNotIn(key(q), seen)
                self.assertEqual(sum(key(q)), int(y))
                seen.add(key(q))
