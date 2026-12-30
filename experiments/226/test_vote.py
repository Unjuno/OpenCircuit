from vote import vote
import unittest


class Vote(unittest.TestCase):
    def test_vote(self):
        self.assertEqual(vote(" h", "a", "a"), "a")
        self.assertEqual(vote(" h", " a", "a"), " h")
