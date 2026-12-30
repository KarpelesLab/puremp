"""Single-rounding products, vector reductions and shared sums."""
import unittest

from puremp import Complex, Float, Int, RoundingMode


class ComplexArithmeticTests(unittest.TestCase):
    def test_add_sub(self):
        x, y = Float(4, 85), Float(1, 127)
        self.assertEqual(x.add_sub(y, 2, RoundingMode.TOWARD_POSITIVE), (6, 3))
        self.assertEqual(x.add_sub(1, 2), (4, 3))
        self.assertEqual([v.precision for v in x.add_sub(y)], [127, 127])
        with self.assertRaises(TypeError):
            x.add_sub("2")
        with self.assertRaises(ValueError):
            x.add_sub(float("nan"))

    def test_product_and_quotient(self):
        x, y = Complex(3, 4, 80), Complex(1, -2, 130)
        self.assertEqual(x.mul(y), 11 - 2j)
        self.assertEqual(x.mul(y, 2, RoundingMode.TOWARD_NEGATIVE), 8 - 2j)
        self.assertEqual(x.mul(y, 2, RoundingMode.TOWARD_POSITIVE), 12 - 2j)
        self.assertEqual(x.mul(y).precision, 130)
        self.assertEqual(x.div(1 - 2j), -1 + 2j)
        self.assertEqual(x.div(1, 100).precision, 100)
        self.assertEqual(x.fma(y, x), 14 + 2j)
        # Rounding the intermediate product first would give 1 instead of 0.
        self.assertEqual(x.fma(y, -11 + 2j, 2), 0)
        with self.assertRaises(ZeroDivisionError):
            x.div(0)
        with self.assertRaises(TypeError):
            x.fma(1, object())

    def test_vectors(self):
        x, y = Complex(3, 4, 80), Complex(1, -2, 130)
        self.assertEqual(Complex.sum(iter([x, y])), 4 + 2j)
        self.assertEqual(Complex.sum([x, y]).precision, 130)
        self.assertEqual(Complex.dot([x, y], [y, x]), 22 - 4j)
        self.assertEqual(Complex.inner_product([x], [y]), -5 - 10j)
        self.assertEqual(Complex.inner_product([x, y], [x, y]), 30)
        self.assertEqual(Complex.squared_norm([x, y]), 30)
        self.assertEqual(Complex.norm([x]), 5)
        self.assertEqual(Complex.norm([x], 2, RoundingMode.TOWARD_POSITIVE), 6)
        self.assertEqual(Complex.sum([]), 0)
        self.assertEqual(Complex.dot([], []), 0)
        self.assertEqual(Complex.norm([]), 0)
        self.assertEqual(Complex.sum([2**160 + 1, -Int(2**160), Float(0.5), 3j], 8), 1.5 + 3j)
        with self.assertRaises(ValueError):
            Complex.inner_product([x], [])
        with self.assertRaises(ValueError):
            Complex.norm([float("inf")])
        with self.assertRaises(TypeError):
            Complex.dot([x], [None])


if __name__ == "__main__":
    unittest.main()
