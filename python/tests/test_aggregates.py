"""Aggregate handle ownership, matrix arithmetic and binary enclosures."""

import copy
import gc
import math
import pickle
import unittest
from unittest.mock import patch
import weakref

from puremp import Complex, Float, Int, Interval, Matrix, Rational, RoundingMode


class ComplexTests(unittest.TestCase):
    def test_arithmetic(self):
        z = Complex(3, 4, precision=100)
        self.assertEqual(z.precision, 100)
        self.assertEqual(complex(z), 3 + 4j)
        self.assertEqual(abs(z), 5)
        self.assertEqual(abs(z).precision, 100)
        self.assertEqual(z.conjugate(), 3 - 4j)
        self.assertEqual(z * z.conjugate(), 25)
        self.assertEqual(25 / z, z.conjugate())
        self.assertEqual(z / z, 1)
        self.assertEqual(4 - z, 1 - 4j)
        self.assertEqual(2j + z, 3 + 6j)
        self.assertEqual(-z, -3 - 4j)
        self.assertEqual(z.sqrt(), 2 + 1j)
        self.assertEqual(Complex(-4, -0.0).sqrt(), -2j)
        self.assertEqual(Complex(-4, 0.0).sqrt(), 2j)
        self.assertFalse(Complex())
        self.assertTrue(z)
        with self.assertRaises(TypeError):
            z < z
        with self.assertRaises(ZeroDivisionError):
            z / 0

    def test_precision_and_equality(self):
        z = Complex(Float.pi(81), Float(1, 20))
        self.assertEqual((z.real.precision, z.imag.precision), (81, 81))
        self.assertEqual((z * Complex(1, precision=100)).precision, 100)
        self.assertEqual(Complex(z, precision=32).precision, 32)
        self.assertIs(Complex(z), z)
        # Equality must not round an integer to the precision of the left operand.
        self.assertNotEqual(Complex(4, precision=2), 5)
        self.assertEqual(5 - Complex(4, precision=2), 1)
        self.assertNotEqual(Complex(4, 1), 4)
        for bad in (math.nan, math.inf, -math.inf):
            with self.assertRaises(ValueError):
                Complex(1, bad)
        with self.assertRaises(TypeError):
            Complex(z, 1)


class IntervalTests(unittest.TestCase):
    def test_outward_rounding(self):
        x = Rational(1, 10)
        a = Interval("0.1", precision=13)
        self.assertEqual(a.lower, Float(x, 13, RoundingMode.TOWARD_NEGATIVE))
        self.assertEqual(a.upper, Float(x, 13, RoundingMode.TOWARD_POSITIVE))
        self.assertIn(x, a)
        self.assertNotIn(x, Interval(a.lower))
        self.assertNotIn("0.1", Interval(a.upper))
        self.assertIn(a, Interval(a, precision=7))
        self.assertIn(a.lower, a)
        self.assertTrue(a.contains(a.upper))
        self.assertIn("0.2", a + x)
        self.assertIn(Rational(1, 100), a * a)
        self.assertIn(Rational(1, 3), Interval(1) / 3)
        self.assertEqual(4 - Interval(1, 3), Interval(1, 3))
        self.assertEqual(6 / Interval(2, 3), Interval(2, 3))
        self.assertEqual((a + Interval(0, precision=100)).precision, 100)
        self.assertEqual(Interval(Float(1, 12), Float(2, 31)).precision, 31)
        self.assertIn(0, Interval(-math.inf, math.inf))

    def test_elementary_functions(self):
        self.assertEqual(Interval(-1, 4).sqrt(), Interval(0, 2))
        self.assertIn(1, Interval(0).exp())
        self.assertIn(0, Interval(1).ln())
        self.assertIn(1, Interval(1, 2).sin())
        self.assertIn(-1, Interval(3, 4).cos())
        self.assertIn(0, Interval(-1, 1).tan())
        with self.assertRaises(ValueError):
            Interval(1, 2).tan()
        with self.assertRaises(ValueError):
            Interval(-4, -1).sqrt()
        with self.assertRaises(ValueError):
            Interval(-1, 2).ln()
        with self.assertRaises(ZeroDivisionError):
            1 / Interval(-1, 1)

    def test_order_is_checked_before_rounding(self):
        for lo, hi in [
            ("1.000002", "1.000001"), (Float(1, 2), "0.999999"),
            ("1.0001", Float(1, 2)), (math.nan, 2), (4, 3),
        ]:
            with self.assertRaises(ValueError):
                Interval(lo, hi, 2)


class MatrixTests(unittest.TestCase):
    def test_exact_arithmetic(self):
        a = Matrix([[1, 2], [3, 4]])
        self.assertEqual(a.shape, (2, 2))
        self.assertEqual(a.rank(), 2)
        self.assertEqual(a.determinant(), -2)
        self.assertEqual(a.T, Matrix([[1, 3], [2, 4]]))
        self.assertEqual(a.inverse(), Matrix([[-2, 1], ["3/2", "-1/2"]]))
        self.assertEqual(a @ a.inverse(), Matrix([[1, 0], [0, 1]]))
        self.assertEqual((a + a) - a, a)
        b = Matrix((iter(row) for row in [["0.5", Rational(1, 3), Int(3)]]))
        self.assertEqual(b[0], (Rational(1, 2), Rational(1, 3), Int(3)))
        self.assertEqual(b[-1, -2], Rational(1, 3))
        self.assertEqual(b @ b.T, Matrix([["337/36"]]))
        self.assertEqual(Matrix([[2, 4], [1, 2]]).rank(), 1)

    def test_empty_shapes(self):
        a = Matrix([[], []])
        self.assertEqual(a.shape, (2, 0))
        self.assertEqual(a.T.shape, (0, 2))
        self.assertEqual(a @ a.T, Matrix([[0, 0], [0, 0]]))
        self.assertEqual(Matrix([]).determinant(), 1)
        self.assertEqual(Matrix([]).inverse(), Matrix([]))

    def test_failures(self):
        a = Matrix([[1, 2]])
        for index in [(1, 0), (0, 2), (-2, 0), (0,), (0, 2**100)]:
            with self.assertRaises(IndexError):
                a[index]
        with self.assertRaises(ValueError):
            Matrix([[1], []])
        with self.assertRaises(ValueError):
            a + a.T
        with self.assertRaises(ValueError):
            a @ a
        with self.assertRaises(ValueError):
            a.determinant()
        with self.assertRaises(ValueError):
            Matrix([[1, 2], [2, 4]]).inverse()
        with self.assertRaises(TypeError):
            a < a


class HandleTests(unittest.TestCase):
    def test_older_library(self):
        for cls in (Complex, Interval, Matrix):
            with patch.object(cls, "_api", object()):
                with self.assertRaises(NotImplementedError):
                    cls(0)

    def test_copy_and_pickle(self):
        for x in [Complex(3, -0.0, 87), Interval("1/3", precision=101),
                  Matrix([["4/9"]]), Matrix([[], []]).T]:
            self.assertIs(copy.copy(x), x)
            self.assertIs(copy.deepcopy(x), x)
            with self.assertRaises(AttributeError):
                x._Handle__address = 1
            for protocol in (0, pickle.HIGHEST_PROTOCOL):
                restored = pickle.loads(pickle.dumps(x, protocol))
                self.assertIsNot(x, restored)
                self.assertEqual(restored, x)
                self.assertEqual(repr(restored), repr(x))

    def test_components_outlive_parent(self):
        for cls, build, component in [
            (Complex, lambda: Complex(3, 4), lambda x: x.real),
            (Interval, lambda: Interval(3, 4), lambda x: x.lower),
            (Matrix, lambda: Matrix([[3]]), lambda x: x[0, 0]),
        ]:
            with patch.object(cls._api, "free", wraps=cls._api.free) as release:
                obj = build()
                ref = weakref.ref(obj)
                part = component(obj)
                del obj
                gc.collect()
                self.assertIsNone(ref())
                release.assert_called_once()
                self.assertEqual(part, 3)

    def test_precision_and_text_validation(self):
        for cls in [Complex, Interval]:
            with self.assertRaises(ValueError):
                cls(1, precision=0)
            with self.assertRaises(OverflowError):
                cls(1, precision=1 << 30)
            with self.assertRaises(ValueError):
                cls("1\0")
        with self.assertRaises(ValueError):
            Matrix([["3\0/4"]])
