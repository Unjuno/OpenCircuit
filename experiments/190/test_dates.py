import unittest
from dates import dates


class Dates(unittest.TestCase):
    def test_transpose(self):
        seen = set()
        for prompt, answer in dates(19001):
            lines = prompt.splitlines()
            self.assertEqual(len(lines), 5)
            m, d = lines[-1][:5].split("-")
            self.assertEqual(answer, f" {d}/{m}")
            self.assertNotIn(answer, prompt)
            self.assertNotIn((m, d), seen)
            seen.add((m, d))
        self.assertEqual(len(seen), 120)
