import unittest
from lists import groups, triples, examples


class Test(unittest.TestCase):
    def test_groups(self):
        self.assertEqual(len(set(groups())), 90)
        self.assertEqual(len({tuple(x) for x in triples()}), 90)
        for k in ["sort", "reverse"]:
            rows = list(examples(k))
            self.assertEqual(sum(str(a) == y for a, (q, y) in zip(triples(), rows)), 30)
            for a, (q, y) in zip(triples(), rows):
                self.assertIn(str(a), q.splitlines()[-1])
                self.assertEqual(y, str(sorted(a) if k == "sort" else a[::-1]))
