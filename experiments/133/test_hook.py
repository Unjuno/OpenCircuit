import unittest, torch
from prompts import replace


class Test(unittest.TestCase):
    def test_positions(self):
        m = torch.nn.Identity()
        x = torch.arange(-9.0, 0.0).reshape(1, 9, 1)
        for donor in [m, torch.nn.ReLU()]:
            h = m.register_forward_hook(replace(3, donor))
            y = m(x)
            h.remove()
            self.assertTrue(torch.equal(x[:, :6], y[:, :6]))
            self.assertTrue(torch.equal(donor(x)[:, 6:], y[:, 6:]))
