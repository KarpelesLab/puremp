"""Laurent coefficients and full-strip and critical-line zero counts."""
import unittest

from puremp import (CertifiedZero, Complex, DirichletCharacter as Chi, Float, Interval,
                    PeriodicDirichletSeries, QuadraticZeta, Rational, RoundingMode)


class PoleTerms(unittest.TestCase):
    def test_missing_factors(self):
        principal = Chi.principal(210)
        self.assertEqual(principal.l_residue(), Rational(8, 35))
        self.assertGreater(principal.euler_kronecker(), 1)
        for mode in RoundingMode:
            c = principal.l_laurent(3, 83, mode)
            self.assertEqual(len(c), 4)
            self.assertEqual(c[0], principal.l_finite_part(83, mode))
            self.assertEqual(c[0], principal.l_regularized(1, 83, mode))
            self.assertEqual(c[1], principal.l_regularized_derivative(1, 83, mode))
            self.assertEqual(c[1], principal.l_regularized_derivative(1+0j, 83, mode))
            self.assertTrue(all(type(y) is Float and y.precision == 83 for y in c))
        self.assertEqual(Chi.principal(1).l_laurent(0)[0], 0.5772156649015329)
        k = QuadraticZeta(-4)
        self.assertEqual(k.laurent(3, 99)[0], k.finite_part(99))
        with self.assertRaises(ValueError):
            k.laurent(256)

    def test_characters_and_periods(self):
        chi = Chi.from_exponents(5, 4, [None, 0, 1, 3, 2])
        self.assertEqual(chi.l_residue(), 0)
        self.assertEqual(chi.l_laurent(0), (chi.l(1),))
        self.assertEqual(chi.l_finite_part(81), chi.l(1, 81))
        self.assertEqual(chi.l_regularized(2j, 63), chi.l(2j, 63))
        self.assertEqual(chi.l_regularized_derivative(1, 63), chi.l_derivative(1, 63))
        self.assertEqual(chi.l_laurent(1, 63)[1], chi.l_derivative(1, 63))
        for c in (chi, chi**2):
            row = PeriodicDirichletSeries.from_character(c).laurent(3, 79)
            self.assertEqual(c.l_laurent(3, 79), row)
            self.assertIsInstance(row[0], Float if c.is_real else Complex)
            self.assertEqual(row[0].precision, 79)
        with self.assertRaises(ValueError):
            chi.euler_kronecker()
        with self.assertRaises(ValueError):
            chi.l_laurent(257)
        with self.assertRaises(ValueError):
            chi.local_component(6)
        self.assertEqual((chi * Chi.quadratic(-4)).local_component(5), chi)


class CriticalLine(unittest.TestCase):
    def test_classical(self):
        zeta = Chi.principal(1)
        t = Float(30, 91)
        self.assertEqual(t.zeta_zero_count(), 3)
        self.assertEqual(zeta.critical_strip_zero_count(Interval(-30, 30)), 6)
        self.assertEqual(zeta.theta(t), t.riemann_siegel_theta())
        self.assertEqual(zeta.theta_derivative(t), t.riemann_siegel_theta_derivative())
        self.assertEqual(t.hardy_z_and_derivative(), (t.hardy_z(), t.hardy_z_derivative()))
        self.assertEqual(t.hardy_z_and_derivative(), zeta.hardy_z_and_derivative(t))
        with self.assertRaises(ValueError):
            t.zeta_zero_count(0)
        with self.assertRaises(ValueError):
            Float(0).zeta_zero_count()

    def test_complex_character(self):
        chi = Chi.from_exponents(5, 4, [None, 0, 1, 3, 2])
        t = Float(-6, 90)
        self.assertEqual(chi.hardy_z_and_derivative(t), (chi.hardy_z(t), chi.hardy_z_derivative(t)))
        self.assertEqual(chi.hardy_z(t), chi.conjugate().hardy_z(-t))
        window = Interval(-10, 10, 96)
        roots = chi.hardy_z_zeros(window, 1e-19)
        self.assertEqual(len(roots), 4)
        self.assertEqual(len(roots), chi.critical_strip_zero_count(window))
        self.assertEqual(float(roots[1].upper), -4.132903705212851)
        self.assertEqual(float(roots[2].lower), 6.1835781954508535)
        for root in roots:
            self.assertIn(0, chi.hardy_z_interval(root))
            self.assertNotIn(0, chi.hardy_z_derivative_interval(root))
        root = chi.hardy_z_zero(Interval(6, 7, 96), 1e-19)
        self.assertIsInstance(root, CertifiedZero)
        self.assertTrue(root.unique and root.evaluations <= 96)
        self.assertEqual(float(root.enclosure.lower), float(roots[2].lower))
        self.assertEqual(chi.hardy_z_zeros(Interval(0, 1), 1e-10), ())
        with self.assertRaises(ValueError):
            chi.hardy_z_zeros(window, 1e-19, budget=1)
        with self.assertRaises(ValueError):
            chi.critical_strip_zero_count(window, budget=1)
        with self.assertRaises(ValueError):
            chi.induce(10).hardy_z(t)
        with self.assertRaises(TypeError):
            chi.hardy_z(1j)
        with self.assertRaises(TypeError):
            chi.hardy_z_zeros(6, 1e-10)
