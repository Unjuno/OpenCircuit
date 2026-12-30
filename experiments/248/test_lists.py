from lists import triples, train_triples
import unittest


class Test(unittest.TestCase):
    def test_split(self):
        self.assertEqual(len(triples()), 71)
        self.assertEqual(
            len({tuple(sorted(x)) for x in train_triples() + triples() + [[4, 2, 7]]}),
            120,
        )
