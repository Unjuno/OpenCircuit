import unittest
from run import tables


class Test(unittest.TestCase):
    def test(self):
        x = tables().reshape(128, 4, 2, 23)
        self.assertTrue((x[:, :, 0, :18] == x[:, :, 1, :18]).all())
        self.assertTrue((x[:, :, 0, 20] != x[:, :, 1, 20]).all())
