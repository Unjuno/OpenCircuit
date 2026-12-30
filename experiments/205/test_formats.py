from formats import render
import unittest


class Formats(unittest.TestCase):
    def test_both(self):
        self.assertEqual(
            render("01-15 => 15/01\n02-15 =>", " 15/02", 3),
            ("01/15 -> 15-01\n02/15 ->", " 15-02"),
        )
