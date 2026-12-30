"""Exact integer paths for rational matrices, including older C libraries."""

import gc
import unittest
from unittest.mock import patch

from puremp import Int, Matrix, Rational


class MatrixIntegerTests(unittest.TestCase):
    def check_integer_row(self, values):
        m = Matrix((iter(values) for _ in range(1)))
        self.assertEqual(m.shape, (1, len(values)))
        self.assertIs(Matrix(m), m)
        for j, expected in enumerate(values):
            value = m.integer(0, j)
            self.assertIsInstance(value, Int)
            self.assertEqual(value, Int(expected))
            self.assertEqual(m.integer(-1, j - len(values)), value)
            self.assertEqual(m[0, j], Rational(expected))

    def test_exact_integer_paths(self):
        self.check_integer_row([-(1 << 63), -1, 0, (1 << 63) - 1])
        self.check_integer_row([-(1 << 63) - 1, 1 << 63, 1 << 16100])
        self.check_integer_row([Int(-7), 5, Int(1 << 80)])
        self.check_integer_row([])
        self.assertEqual(Matrix([]).shape, (0, 0))
        self.assertEqual(Matrix(iter(()) for _ in range(3)).shape, (3, 0))

    def test_input_and_output_lifetimes(self):
        m = Matrix((Int(j + 2**200) for j in range(20)) for _ in range(2))
        gc.collect()
        entry = m.integer(1, 19)
        del m
        gc.collect()
        self.assertEqual(entry, Int(2**200 + 19))

    def test_mixed_generator_rows(self):
        rows = [[-1, 2], [Int(3), 2**100], ["5/4", -0.5], [Rational(6, 3), 7]]
        m = Matrix(iter(row) for row in rows)
        self.assertEqual(m.shape, (4, 2))
        self.assertEqual(m.integer(1, 1), Int(2**100))
        self.assertEqual(m[2, 0], Rational(5, 4))
        self.assertEqual(m[2, 1], Rational(-1, 2))
        self.assertEqual(m.integer(3, 0), Int(2))
        self.assertEqual(m.integer(3, 1), Int(7))
        with self.assertRaises(ValueError):
            m.integer(2, 0)
        with self.assertRaises(ValueError):
            m.integer(2, 1)
        for position in ((-5, 0), (4, 1), (0, 2**100), (0, -3)):
            with self.assertRaises(IndexError):
                m.integer(*position)
        with self.assertRaises(TypeError):
            m.integer(0.5, 0)

    def test_bad_input_shapes(self):
        for rows in ([[1], []], [[1], [2, "3/4"]], [[1], ["3/4"], [1, 2]]):
            with self.assertRaises(ValueError):
                Matrix(iter(row) for row in rows)
        for rows in ("", b"", ["12"], [b"12"], [[1, 2], "34"]):
            with self.assertRaises(TypeError):
                Matrix(rows)

    def test_legacy_construction_and_access(self):
        # Simulate older versions with no integer matrix entry points.
        api = Matrix._api
        names = ["from_i64", "from_ints", "get_integer"]
        with patch.dict(vars(api)):
            for name in names:
                vars(api).pop(name, None)
            self.check_integer_row([3, Int(-5), 2**100])
            with self.assertRaises(ValueError):
                Matrix([["3/2"]]).integer(0, 0)
        with patch.dict(vars(api)):
            vars(api).pop("from_ints", None)
            self.check_integer_row([1 << 63, Int(-(1 << 63))])


if __name__ == "__main__":
    unittest.main()
