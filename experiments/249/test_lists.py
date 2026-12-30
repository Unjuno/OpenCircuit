from lists import triples
import unittest


class Test(unittest.TestCase):
    def test_order(self):
        for r in triples():
            self.assertNotEqual(r, r[::-1])
            if r == sorted(r):
                self.assertNotEqual(r[::-1], sorted(r))
