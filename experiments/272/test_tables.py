from tables268 import *
import unittest


class Test(unittest.TestCase):
    def test_data(self):
        from tokenizers import Tokenizer

        a, b = [
            data(Tokenizer.from_file("/tmp/SmolLM2-135M" + n + "/tokenizer.json"))
            for n in ("", "-Instruct")
        ]
        np.testing.assert_array_equal(a, b)
        m = match(a[:, :26])
        np.testing.assert_array_equal(m.sum(0), [32] * 4)
        self.assertEqual(len(set(map(tuple, a[:, :24]))), 128)
        for row, i in zip(a, m.argmax(1)):
            np.testing.assert_equal(row[6 * i + 2 : 6 * i + 5], row[-3:])
