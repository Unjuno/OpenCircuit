from addition import key, prior, examples, fresh, varied
import unittest


class Test(unittest.TestCase):
    def test_disjoint(self):
        seen = {
            key(q)
            for rows in [prior(), examples("train"), examples("val"), fresh()]
            for q, y, c in rows
        }
        seen.update(key(s) for s in next(prior())[0].splitlines()[:-1])
        rows = list(varied())
        self.assertEqual(len(rows), 160)
        for i, (q, y, c) in enumerate(rows):
            self.assertEqual(c, i % 16 >= 8)
            if i % 16 == 0:
                for line in q.splitlines()[:-1]:
                    self.assertNotIn(key(line), seen)
                    seen.add(key(line))
            self.assertNotIn(key(q), seen)
            seen.add(key(q))
            self.assertEqual(sum(key(q)), int(y))
