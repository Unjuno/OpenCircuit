import unittest, torch
from prompts import remove_head


class Test(unittest.TestCase):
    def test_width(self):
        x = torch.ones(2, 7, 128)
        y = remove_head(2)(None, (x,))[0]
        self.assertEqual(y[:, -1, 64:96].sum(), 0)
        self.assertEqual((x - y).sum(), 64)
