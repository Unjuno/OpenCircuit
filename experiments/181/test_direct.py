import torch, unittest
from intervention import replacement


class Direct(unittest.TestCase):
    def test_modes(self):
        base = torch.nn.Identity()
        donor = lambda x: 3 * x
        x = torch.ones(2, 3, 4)
        for mode, value in zip(["plus", "minus", "masked"], [3, -1, 0]):
            handle = base.register_forward_hook(replacement(donor, mode))
            self.assertTrue(torch.equal(base(x), value * x))
            handle.remove()
            self.assertTrue(torch.equal(base(x), x))
