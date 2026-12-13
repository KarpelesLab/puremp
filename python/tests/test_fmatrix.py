"""Floating matrix arithmetic and numerical linear algebra."""
import unittest

from puremp import Float, FloatMatrix, RoundingMode


class FloatingArithmeticTests(unittest.TestCase):
    def test_operations(self):
        a = FloatMatrix([[2, 1], [4, 3]], 90)
        b = FloatMatrix([[1, 0], [1, 1]], 110)
        self.assertEqual((a + b).precision, 110)
        self.assertEqual(a + b - b, a)
        self.assertEqual(a @ b, FloatMatrix([[3, 1], [7, 3]]))
        self.assertEqual(a.sub(b, 71).precision, 71)
        self.assertEqual(a.add(b, 1, RoundingMode.TOWARD_ZERO)[0, 0], 2)
        self.assertEqual(a.matmul(b, 1, RoundingMode.TOWARD_POSITIVE)[0, 0], 4)

    def test_exact_products(self):
        huge = 2**120
        x = FloatMatrix([[huge + 1, -huge]], precision=128)
        y = FloatMatrix([[huge - 1], [huge]], precision=128)
        self.assertEqual(x.matmul(y, 2)[0, 0], -1)
        self.assertEqual(x @ y, FloatMatrix([[-1]]))

    def test_empty_and_errors(self):
        x = FloatMatrix([[], []])
        self.assertEqual((x.T @ x).shape, (0, 0))
        self.assertEqual(x @ x.T, FloatMatrix([[0, 0], [0, 0]]))
        self.assertEqual((x + x).shape, (2, 0))
        with self.assertRaises(ValueError):
            x @ x
        with self.assertRaises(ValueError):
            x + x.T
        with self.assertRaises(TypeError):
            x @ Float(1)
        with self.assertRaises(TypeError):
            x.sub(x, 80, 0)
