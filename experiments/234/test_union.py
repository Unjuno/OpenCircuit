from evaluate import ceilings, np
import unittest


class Test(unittest.TestCase):
    def test_upper(self):
        a, b = ceilings(np.array([[[True, False], [False, True]]]))
        self.assertTrue(b[0] and not a[0])
