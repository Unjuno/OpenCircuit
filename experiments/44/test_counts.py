import unittest
import numpy as np
from evaluate import opportunities


class Test(unittest.TestCase):
    def test(self):
        q = np.eye(5, dtype=bool)[[0, 1, 3, 2, 3, 3, 3, 4]]
        self.assertEqual(
            opportunities(q),
            dict(
                native_oracle=1,
                plus_selected=3,
                new_queries=4,
                selected_alone_required=1,
                new_queries_beyond_control=4,
            ),
        )
