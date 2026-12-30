import unittest
import numpy as np
from pathlib import Path
import json


class Test(unittest.TestCase):
    def test_sets(self):
        z = json.loads(Path("../317/lock.json").read_text())
        from design import draws

        a = np.array(z["selected"])
        self.assertEqual(len(set(map(tuple, draws()))), 10)
        for b in draws():
            self.assertFalse(set(a) & set(b))
            self.assertEqual(len(set(b)), 8)
            np.testing.assert_equal(np.sort(a // 9), np.sort(np.array(b) // 9))
