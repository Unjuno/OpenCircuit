from lists import quads, examples
import unittest, ast


class Test(unittest.TestCase):
    def test_sample(self):
        rows = quads()
        self.assertEqual(len({tuple(sorted(r)) for r in rows}), 64)
        for op in ["sort", "reverse"]:
            for r, (q, y) in zip(rows, examples(op)):
                self.assertIn(str(r), q.splitlines()[-1])
                self.assertEqual(
                    ast.literal_eval(y),
                    sorted(r) if op == "sort" else list(reversed(r)),
                )


class Protocol(unittest.TestCase):
    def test_lock(self):
        from lists import json, Path, np

        z = np.array(json.loads(Path("../251/lock.json").read_text()))
        self.assertEqual((z != 1).sum(1).tolist(), [0, 8, 1, 8, 8])
        np.testing.assert_equal(np.sort(z[1]), np.sort(z[4]))

    def test_demo(self):
        self.assertTrue(
            all(len(set(a)) == 4 and sorted(a) != [2, 3, 4, 7] for a in quads())
        )
