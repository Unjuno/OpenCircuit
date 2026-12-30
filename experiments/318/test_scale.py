import unittest
import numpy as np
from pathlib import Path
import json


class Test(unittest.TestCase):
    def test_sets(self):
        z = json.loads(Path("../317/lock.json").read_text())
        a, b = [np.array(z[k]) for k in ["selected", "random"]]
        self.assertEqual(len(set(a)), 8)
        self.assertEqual(len(set(b)), 8)
        np.testing.assert_equal(np.sort(a // 9), np.sort(b // 9))
