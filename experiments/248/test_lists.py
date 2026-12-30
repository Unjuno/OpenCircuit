from lists import triples, train_triples
import unittest


class Test(unittest.TestCase):
    def test_split(self):
        self.assertEqual(len(triples()), 71)
        self.assertEqual(
            len({tuple(sorted(x)) for x in train_triples() + triples() + [[4, 2, 7]]}),
            120,
        )

    def test_rule(self):
        from evaluate import select
        import ast
        from pathlib import Path

        def tree(path):
            return ast.dump(
                next(
                    n
                    for n in ast.parse(Path(path).read_text()).body
                    if getattr(n, "name", None) == "select"
                )
            )

        self.assertEqual(tree("evaluate.py"), tree("../247/run.py"))
        self.assertEqual(select(["312", "312", "123"], [1, 2, 3])[0], 1)
        self.assertEqual(select(["111", "111", "321"], [1, 2, 3])[0], 2)
