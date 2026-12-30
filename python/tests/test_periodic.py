"""Continuation of periodic sequences and derivatives of completed functions."""

import copy
import itertools
import pickle
import unittest
from unittest.mock import patch

from puremp import (
    Complex, DirichletCharacter, Float, Int, PeriodicDirichletSeries as Periodic,
    Rational, RoundingMode,
)


class Periods(unittest.TestCase):
    def test_exact(self):
        f = Periodic(iter([Int(1), -1, Rational(1, 3)] * 6))
        self.assertEqual(f.period, 3)
        self.assertTrue(f.is_real)
        self.assertEqual(f.coefficients(), (1, -1, Rational(1, 3)))
        self.assertEqual(tuple(f), f.coefficients())
        self.assertEqual(f[10**100], 1)
        self.assertEqual(f.coefficient(6), Rational(1, 3))
        self.assertEqual(f.residue, Rational(1, 9))
        self.assertEqual(f.value_at_nonpositive(0), Rational(1, 6))
        self.assertEqual(f, Periodic(["1", "-1", "1/3"]))
        self.assertEqual(Periodic([0] * 65536).period, 1)
        self.assertEqual(Periodic([(1, 0)]).residue, 1)

    def test_gaussian(self):
        f = Periodic([("1/3", "1/8"), "-5/17", 0.5j, 0, (Rational(2, 7), "-7/16")])
        self.assertFalse(f.is_real)
        self.assertEqual(f[6], (Rational(1, 3), Rational(1, 8)))
        self.assertEqual(f[3], (0, Rational(1, 2)))
        self.assertEqual(f.residue, (Rational(116, 1785), Rational(3, 80)))
        self.assertIs(copy.deepcopy(f), f)
        self.assertEqual(pickle.loads(pickle.dumps(f)), f)
        self.assertEqual(Periodic(f.coefficients()), f)
        with self.assertRaises(AttributeError):
            f.period = 7

    def test_characters(self):
        beta = DirichletCharacter.quadratic(-4)
        g = Periodic.from_character(beta)
        self.assertEqual(g, Periodic([1, 0, -1, 0]))
        self.assertEqual(g.value_at_nonpositive(2), Rational(-1, 2))
        chi = DirichletCharacter.from_exponents(5, 4, [None, 0, 1, 3, 2])
        f = Periodic.from_character(chi)
        self.assertEqual(f, Periodic([1, 1j, -1j, -1, 0]))
        self.assertEqual(f.value_at_nonpositive(0), (Rational(3, 5), Rational(1, 5)))
        for mode in RoundingMode:
            for h, c, s in [(g, beta, Float(1, 83)), (g, beta, 1j),
                            (f, chi, 1), (f, chi, Complex(2, 1.25, 77))]:
                a, b = h.value_and_derivative(s, rounding=mode)
                self.assertEqual(a, c.l(s, rounding=mode))
                self.assertEqual(b, c.l_derivative(s, rounding=mode))
                self.assertEqual(a.precision, getattr(s, "precision", 53))
                self.assertIsInstance(a, Float if isinstance(s, Float) and h.is_real else Complex)
                self.assertEqual(h(s, rounding=mode), a)
                self.assertEqual(h.derivative(s, rounding=mode), b)

    def test_finite_parts(self):
        f = Periodic([1+1j, -1+1j])  # eta(s) + i zeta(s)
        self.assertEqual(f.residue, (0, 1))
        self.assertEqual(f.value_at_nonpositive(1), (Rational(1, 4), Rational(-1, 12)))
        self.assertEqual(f.regularized_and_derivative(1),
                         (0.6931471805599453 + 0.5772156649015329j,
                          0.15986890374243098 + 0.07281584548367673j))
        for h in (f, Periodic([1])):
            for mode in RoundingMode:
                for s in (1, 2 + 1j):
                    pair = h.regularized_and_derivative(s, 100, mode)
                    self.assertEqual(pair[0].precision, 100)
                    self.assertEqual(pair[0], h.regularized(s, 100, mode))
                    self.assertEqual(pair[1], h.regularized_derivative(s, 100, mode))
            for op in (h.value, h.derivative, h.value_and_derivative):
                with self.assertRaises(ValueError):
                    op(1)
        self.assertEqual(Periodic([1, -7, 1, 9]).value_and_derivative(2), (0, 0))

    def test_errors(self):
        for entries in ([], itertools.repeat(1), [(1, 2, 3)], [float("nan")]):
            with self.assertRaises(ValueError):
                Periodic(entries)
        with self.assertRaises(TypeError):
            Periodic("123")
        with self.assertRaises(TypeError):
            Periodic.from_character(1)
        cubic = DirichletCharacter.from_exponents(7, 3, [None, 0, 2, 1, 1, 2, 0])
        with self.assertRaises(ValueError):
            Periodic.from_character(cubic)
        f = Periodic([1])
        with self.assertRaises(IndexError):
            f[0]
        with self.assertRaises(OverflowError):
            f.value_at_nonpositive(-1)
        with self.assertRaises(ValueError):
            f.value_at_nonpositive(513)
        with self.assertRaises(TypeError):
            f.value_and_derivative("1")
        with self.assertRaises(ValueError):
            f.regularized_and_derivative(1, 0)
        with self.assertRaises(TypeError):
            f.derivative(2, 80, 0)
        with patch.object(Periodic._api, "new", None):
            with self.assertRaises(NotImplementedError):
                Periodic([1])


class Completed(unittest.TestCase):
    def test_entire_xi(self):
        self.assertEqual(Float(0.5).riemann_xi_derivative(), 0)
        self.assertEqual(Float(1).riemann_xi_derivative(), 0.011547854483060517)
        self.assertEqual(Complex(-2).riemann_xi_derivative(), -0.06565338350577613)
        s = Complex(0.5, 14.125, 81)
        d = s.riemann_xi_derivative()
        self.assertEqual(d.precision, 81)
        self.assertEqual(d.real, 0)
        self.assertEqual(d, -(1-s).riemann_xi_derivative())
        self.assertEqual(s.riemann_xi_derivative(53, RoundingMode.TOWARD_NEGATIVE),
                         -(1-s).riemann_xi_derivative(53, RoundingMode.TOWARD_POSITIVE))

    def test_slopes(self):
        self.assertEqual(Complex(1).gamma_r_derivative(), -1.5541199559354117)
        self.assertEqual(Complex(1).gamma_c_derivative(), -0.7687478924268658)
        self.assertEqual(Complex(-2).completed_zeta_derivative(), 0.13754328717772893)
        s = Complex(0.5, 2.25, 92)
        self.assertEqual(s.completed_zeta_derivative().real, 0)
        self.assertEqual(s.gamma_c_derivative().precision, 92)
        principal = DirichletCharacter.principal(1)
        for mode in RoundingMode:
            self.assertEqual(principal.completed_l_derivative(s, 81, mode),
                             s.completed_zeta_derivative(81, mode))
        for op in (Complex(-2).gamma_r_derivative, Complex(-1).gamma_c_derivative,
                   Complex(1).completed_zeta_derivative):
            with self.assertRaises(ValueError):
                op()
        with self.assertRaises(ValueError):
            principal.completed_l_derivative(1)
