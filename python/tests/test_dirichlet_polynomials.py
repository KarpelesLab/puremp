"""Dirichlet polynomials and conditional infinite-series enclosures."""

import pickle
import unittest

from puremp import Complex, ComplexInterval, DirichletSeries, Float, Interval, Rational, RoundingMode


class SeriesBounds(unittest.TestCase):
    def test_derivative(self):
        a = DirichletSeries.zeta(32)
        interval = a.enclose_sum_derivative(Float(2, 95), 1)
        self.assertEqual(interval.precision, 95)
        self.assertIn(Float(2, 110).zeta_derivative(), interval)
        box = a.enclose_sum_derivative(2+3j, 1, precision=117)
        expected = Complex(2, 3, 141).zeta_derivative()
        self.assertIn(expected.real, box.real)
        self.assertIn(expected.imag, box.imag)
        with self.assertRaises(ValueError):
            a.enclose_sum_derivative(2, 1, growth=1)
        with self.assertRaises(ValueError):
            a.enclose_sum_derivative(2+3j, -1)

    def test_zeta(self):
        a = DirichletSeries.zeta(32)
        interval = a.enclose_sum(Float(2, 95), 1)
        self.assertIsInstance(interval, Interval)
        self.assertEqual(interval.precision, 95)
        self.assertIn(Float(2, 110).riemann_zeta(), interval)
        z = a.enclose_sum(2+3j, growth=0, bound=1, precision=117)
        self.assertIsInstance(z, ComplexInterval)
        self.assertEqual(z.real.precision, 117)
        self.assertEqual(z.imag.precision, 117)
        value = Complex(2, 3, 141).riemann_zeta()
        self.assertIn(value.real, z.real)
        self.assertIn(value.imag, z.imag)
        self.assertIn(value.imag, pickle.loads(pickle.dumps(z)).imag)
        shifted = DirichletSeries(range(1, 33)).enclose_sum(3, Rational(3, 2), 1)
        self.assertIn(Float(2, 90).riemann_zeta(), shifted)

    def test_finite(self):
        a = DirichletSeries.zeta(4)
        self.assertIn(Float(Rational(25, 12)), a.enclose_sum(1, 0))
        self.assertIn(30, a.enclose_sum(-2, 0))
        self.assertIn(0, a.enclose_sum(Complex(1, 0), 0).imag)

    def test_limits(self):
        a = DirichletSeries.zeta(2)
        for s, c, k in [(2, -1, 0), (2, 1, 1), (1j, 2, 3), (1, 1, 0)]:
            with self.assertRaises(ValueError):
                a.enclose_sum(s, c, k)
        with self.assertRaises(OverflowError):
            a.enclose_sum(1, 0, 1 << 32)
        with self.assertRaises(TypeError):
            a.enclose_sum("2", 1)


class FiniteSums(unittest.TestCase):
    def test_finite_derivative(self):
        a = DirichletSeries.zeta(32)
        self.assertEqual(a.partial_sum_derivative(2), -0.79967117906459843)
        self.assertEqual(a.partial_sum_derivative(2+2j), 0.16594855327903368+0.08831194513115888j)
        for mode in RoundingMode:
            zero = DirichletSeries([1, 1, 0, -1]).partial_sum_derivative(1, 89, mode)
            self.assertEqual(zero, 0)
            slope = a.partial_sum_derivative(Complex(2, 3, 117), rounding=mode)
            self.assertEqual(slope.precision, 117)
            self.assertIn(slope.real, a.enclose_sum_derivative(2+3j, 0).real)

    def test_log_derivative(self):
        a = DirichletSeries.divisor_sigma(1, 12)
        b = a.log_derivative_coefficients()
        self.assertEqual(b, (0, 3, 4, 5, 6, 0, 8, 9, 10, 0, 12, 0))
        self.assertEqual(DirichletSeries.from_log_derivative_coefficients(iter(b)), a)
        with self.assertRaises(ValueError):
            DirichletSeries.from_log_derivative_coefficients([0, 1, 0, 0])
        with self.assertRaises(ValueError):
            DirichletSeries([3, 4]).log_derivative_coefficients()

    def test_exact_and_rounded(self):
        a = DirichletSeries.zeta(4)
        self.assertEqual(a.partial_sum_at_integer(-2), 30)
        self.assertEqual(a.partial_sum_at_integer(1), Rational(25, 12))
        for mode in RoundingMode:
            expected = Float(Rational(25, 12), 107, mode)
            self.assertEqual(a.partial_sum(1, 107, mode), expected)
            self.assertEqual(DirichletSeries([-1, 0, 0, 2]).partial_sum(0.5, 106, mode), 0)
        v = a.partial_sum(Complex(2, 3, 113))
        self.assertEqual(v.precision, 113)
        self.assertEqual(v.real, a.partial_sum(2-3j, 113).real)
        self.assertEqual(v.imag, -a.partial_sum(2-3j, 113).imag)
        self.assertIn(v.real, a.enclose_sum(2+3j, 0).real)
        with self.assertRaises(OverflowError):
            a.partial_sum_at_integer(1 << 31)
        with self.assertRaises(ValueError):
            a.partial_sum(1, 0)
