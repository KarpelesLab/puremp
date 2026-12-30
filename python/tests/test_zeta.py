"""Exact special values and the real and complex analytic families."""

import unittest
from unittest.mock import patch

from puremp import CertifiedZero, Complex, Float, Int, Interval, Rational, RoundingMode


class ExactValues(unittest.TestCase):
    def test_numbers(self):
        self.assertEqual(Rational.bernoulli(12), Rational(-691, 2730))
        self.assertEqual(Rational.bernoulli_numbers(3), (1, Rational(-1, 2), Rational(1, 6), 0))
        self.assertEqual(Int.euler_number(10), -50521)
        self.assertEqual(Int.euler_number(11), 0)
        self.assertEqual(Int.ramanujan_tau(6), -6048)
        self.assertEqual(Int(0).power_sum(0), 0)
        n = Int(10**123 + 7)
        self.assertEqual(n.power_sum(3), (n * (n + 1) // 2)**2)
        for k in range(16):
            self.assertEqual(Int(42).power_sum(k), sum(i**k for i in range(1, 43)))

    def test_polynomials(self):
        x = Rational(1, 3)
        self.assertEqual(x.bernoulli_polynomial(2), Rational(-1, 18))
        self.assertEqual(x.hurwitz_zeta_at_nonpositive(1), Rational(1, 36))
        self.assertEqual(Rational.riemann_zeta_at_nonpositive(3), Rational(1, 120))
        for k in range(1, 17):
            self.assertEqual((x + 1).bernoulli_polynomial(k) - x.bernoulli_polynomial(k),
                             k * x**(k - 1))
            self.assertEqual((x + 1).euler_polynomial(k) + x.euler_polynomial(k), 2 * x**k)
            self.assertEqual(Rational(1).hurwitz_zeta_at_nonpositive(k),
                             Rational.riemann_zeta_at_nonpositive(k))

    def test_errors(self):
        with self.assertRaises(OverflowError):
            Int.euler_number(-1)
        with self.assertRaises(OverflowError):
            Int.ramanujan_tau(1 << 80)
        with self.assertRaises(ValueError):
            Rational.bernoulli_numbers(2049)
        with self.assertRaises(ValueError):
            Int(-2).power_sum(3)
        with self.assertRaises(ValueError):
            Rational(-1).hurwitz_zeta_at_nonpositive(1)
        with patch.object(Int._api, "euler_number", None):
            with self.assertRaises(NotImplementedError):
                Int.euler_number(2)


class Analytic(unittest.TestCase):
    def test_hardy_zero(self):
        bracket = Interval(14, 15, 128)
        tolerance = Float("1e-25", 128)
        result = bracket.hardy_z_zero(tolerance)
        self.assertIsInstance(result, CertifiedZero)
        self.assertTrue(result.unique)
        self.assertLessEqual(result.evaluations, 96)
        root = result.enclosure
        self.assertIn(root, bracket)
        self.assertLessEqual(root.upper - root.lower, tolerance)
        t = Float("14.13472514173469379045725198356247027078425711569924", 160)
        self.assertIn(t, root)
        self.assertIn(0, root.hardy_z())
        self.assertNotIn(0, root.hardy_z_derivative())
        self.assertIn(t.hardy_z_derivative(), root.hardy_z_derivative())
        broad = Interval(14, 26, 128).hardy_z_zero(12, budget=2)
        self.assertFalse(broad.unique)
        self.assertEqual(broad.evaluations, 2)
        with self.assertRaises(ValueError):
            bracket.hardy_z_zero("1e-25", budget=1)
        with self.assertRaises(ValueError):
            Interval(0, 1).hardy_z_zero("0.001")
        with self.assertRaises(OverflowError):
            bracket.hardy_z_zero(1, budget=-1)

    def test_hardy_zeros(self):
        tolerance = Float("1e-20", 96)
        self.assertEqual(Interval(8, 10, 96).hardy_z_zeros("1e-20"), ())
        roots = Interval(282, 284, 96).hardy_z_zeros(tolerance, budget=96)
        self.assertIsInstance(roots, tuple)
        first, second = roots
        self.assertLess(first.upper, second.lower)
        self.assertIn(Float("282.4651147650520962330272011865010242055068", 136), first)
        self.assertIn(Float("283.2111857332338674204938379433289382984557", 136), second)
        for root in roots:
            self.assertLessEqual(root.upper - root.lower, tolerance)
        bracket = Interval(14, 26, 96)
        self.assertEqual(len(bracket.hardy_z_zeros("1e-20")), 3)
        with self.assertRaises(ValueError):
            bracket.hardy_z_zeros(tolerance, budget=2)
        with self.assertRaises(ValueError):
            bracket.hardy_z_zeros(0)
        with self.assertRaises(OverflowError):
            bracket.hardy_z_zeros(tolerance, budget=-1)
        with patch.object(Interval._api, "hardy_z_zeros", None):
            with self.assertRaises(NotImplementedError):
                bracket.hardy_z_zeros(tolerance)

    def test_stieltjes(self):
        self.assertEqual(Float.stieltjes(0, 128), Float.euler_gamma(128))
        self.assertEqual(Float.stieltjes(1), -0.07281584548367673)
        for shift in (None, Float(0.5, 100), Rational(1, 3)):
            for mode in RoundingMode:
                values = Float.stieltjes_constants(4, 87, mode, a=shift)
                self.assertEqual(len(values), 5)
                self.assertTrue(all(v.precision == 87 for v in values))
                self.assertEqual(values, tuple(Float.stieltjes(j, 87, mode, a=shift)
                                               for j in range(5)))
        third = Rational(1, 3)
        g0, g1 = Float.stieltjes_constants(1, 145, a=third)
        self.assertEqual(g0, Float(1, 145).hurwitz_zeta_regularized(third))
        self.assertEqual(-g1, Float(1, 145).hurwitz_zeta_regularized_derivative(third))
        self.assertEqual(Float.stieltjes(3, a=Float(1, 127)).precision, 127)
        with self.assertRaises(ValueError):
            Float.stieltjes_constants(257)
        with self.assertRaises(ValueError):
            Float.stieltjes(0, a=Rational(-1))
        with self.assertRaises(TypeError):
            Float.stieltjes(3, a=1j)
        with self.assertRaises(OverflowError):
            Float.stieltjes(-1)

    def test_exact_shifts(self):
        third = Rational(1, 3)
        for cls in (Float, Complex):
            for mode in RoundingMode:
                x = cls(-1, precision=7)
                self.assertEqual(x.hurwitz_zeta(third, 123, mode), Float(Rational(1, 36), 123, mode))
                self.assertEqual(x.hurwitz_zeta(Float(1, 72)).precision, 72)
                self.assertEqual(x.hurwitz_zeta(1, 90, mode), x.riemann_zeta(90, mode))
            x = cls(1)
            self.assertEqual(x.hurwitz_zeta_regularized(third), 3.1320337800208065)
            self.assertEqual(x.hurwitz_zeta_regularized_derivative(third), 3.25955751591791)
            self.assertEqual(x.hurwitz_zeta_regularized(0.5), 1.9635100260214235)
            self.assertEqual(x.hurwitz_zeta_regularized_derivative(0.5), 1.3534596808049415)
            self.assertEqual(cls(0).hurwitz_zeta_derivative(third), 0.06648211372309433)
            self.assertEqual(cls(0).hurwitz_zeta_derivative(0.5), -0.34657359027997264)

    def test_real_axis(self):
        for cls in (Float, Complex):
            self.assertEqual(cls(1).dirichlet_eta(3, RoundingMode.TOWARD_POSITIVE), 0.75)
            self.assertEqual(cls(1).dirichlet_eta(3, RoundingMode.TOWARD_NEGATIVE), 0.625)
            self.assertEqual(cls(2).dirichlet_beta(), 0.915965594177219)
            self.assertEqual(cls(1).dirichlet_eta_derivative(), 0.15986890374243098)
            self.assertEqual(cls(1).dirichlet_beta_derivative(), 0.19290131679691244)
            self.assertEqual(cls(1).zeta_regularized(), 0.5772156649015329)
            self.assertEqual(cls(1).zeta_regularized_derivative(), 0.07281584548367673)
            self.assertEqual(cls(0).zeta_derivative(), -0.9189385332046728)
            self.assertEqual(cls(0).riemann_xi(), 0.5)
            self.assertEqual(cls(1).riemann_xi(), 0.5)
        self.assertEqual(Float(1).riemann_siegel_theta(), -1.7675479528122904)
        self.assertEqual(Float(1).hardy_z(), -0.7363054628673177)
        self.assertLess(Float(14).hardy_z(), 0)
        self.assertGreater(Float(15).hardy_z(), 0)

    def test_complex(self):
        s = Complex(1, 1)
        self.assertEqual(s.dirichlet_eta_derivative(), 0.1541423273253962 - 0.06822985351613062j)
        self.assertEqual(s.dirichlet_beta_derivative(), 0.14236225385734774 - 0.15031441647989063j)
        self.assertEqual(s.riemann_zeta(), 0.5821580597520036 - 0.9268485643308071j)
        self.assertEqual(s.hurwitz_zeta(Rational(1, 3)), 1.4973099898094044 + 1.6347005514238342j)
        self.assertEqual(s.zeta_derivative(), 1.073808976115708 - 0.010079844187632442j)
        self.assertEqual(s.riemann_xi(131), (1 - s).riemann_xi(131))
        self.assertEqual(s.digamma(), 0.09465032062247698 + 1.0766740474685812j)
        self.assertEqual(s.polygamma(0), s.digamma())
        self.assertEqual(s.polygamma(1), 0.4630000966227638 - 0.7942335427593189j)
        self.assertTrue(Complex(0.5, 512).polygamma(1, 128).real > 0)
        self.assertEqual(Complex(2).gamma_r(120), Complex(1).gamma_c(120))
        self.assertEqual(Complex(2).completed_zeta(), 0.5235987755982989)

    def test_errors(self):
        with self.assertRaises(ValueError):
            Complex(1).riemann_zeta()
        with self.assertRaises(ValueError):
            Complex(1).completed_zeta()
        with self.assertRaises(TypeError):
            Float(2).hurwitz_zeta(1j)
        with self.assertRaises(OverflowError):
            Complex(2).polygamma(-1)
        with self.assertRaises(TypeError):
            Complex(2).hurwitz_zeta(1, rounding=2)
        with self.assertRaises(ValueError):
            Float(1).riemann_xi(precision=0)
        with self.assertRaises(ValueError):
            Float(2).hurwitz_zeta(Rational(0))
        with patch.object(Float._api, "hurwitz_zeta_rational", None):
            self.assertEqual(Float(2).hurwitz_zeta(1), Float(2).riemann_zeta())
            with self.assertRaises(NotImplementedError):
                Float(2).hurwitz_zeta(Rational(1, 3))
