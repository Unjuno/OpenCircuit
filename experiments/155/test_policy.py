import unittest
import sys, runpy, torch as t
from unittest.mock import patch

with patch.object(sys, "argv", ["run.py", "pilot"]):
    policy = runpy.run_path("run.py")


class Test(unittest.TestCase):
    def test_change(self):
        z = t.zeros(3, 9, 6)
        z[:, :, 0] = 2
        z[0, 5, 0] = 10
        z[0, 6, 1] = 5
        z[1, 7, 2] = 4
        self.assertEqual(policy["select"](z).tolist(), [6, 2, 2])
