from addition import examples
import unittest


class Test(unittest.TestCase):
    def test_groups(self):
        seen = set()
        for i, (q, y, c) in enumerate(examples()):
            lines = q.splitlines()
            a, b = map(int, lines[-1].split()[::2][:2])
            key = tuple(sorted((a, b)))
            self.assertNotIn(key, seen)
            seen.add(key)
            self.assertEqual(y, f" {a + b}")
            self.assertEqual(c, i >= 160)
            self.assertEqual(c, a % 10 + b % 10 >= 10)
            for line in lines[:-1]:
                self.assertNotEqual(key, tuple(sorted(map(int, line.split()[::2][:2]))))
        self.assertEqual(len(seen), 320)
