"""Certified special functions and integral-order argument handling."""
import unittest

from puremp import Float, RoundingMode


class SpecialTests(unittest.TestCase):
    def test_expression(self):
        self.assertEqual(Float.eval("2^3^2"), 512)
        self.assertEqual(Float.eval("sqrt(4) + sinpi(1/2)", 160), 3)
        self.assertEqual(Float.eval("pi", 128), Float.pi(128))
        self.assertEqual(Float.eval("1+0.125-1", 3), 0)
        self.assertEqual(Float.eval("1+0.125-1", 3, RoundingMode.TOWARD_POSITIVE), 0.25)
        for expression in ["1/0", "e\x00+1", "2pi", "(", "x", "1" * 16385]:
            with self.assertRaises(ValueError):
                Float.eval(expression)
        with self.assertRaises(TypeError):
            Float.eval(2)

    def test_integral_orders(self):
        one = Float(1, 96)
        self.assertEqual(one.bessel_j(-1), -one.bessel_j(1))
        self.assertEqual(one.bessel_i(-1), one.bessel_i(1))
        self.assertEqual(float(one.bessel_y(0)), 0.08825696421567696)
        self.assertEqual(float(one.bessel_k(0)), 0.42102443824070834)
        self.assertEqual(Float(0.5).polylog(-3), 26)
        self.assertEqual(one.polygamma(1), Float(2, 96).zeta())
        self.assertEqual(one.digamma(), -Float.euler_gamma(96))
        with self.assertRaises(OverflowError):
            one.polygamma(-1)
        with self.assertRaises(OverflowError):
            one.bessel_i(2**64)
        with self.assertRaises(TypeError):
            one.polylog(1.25)
        with self.assertRaises(ValueError):
            Float(-1).bessel_y(3)

    def test_airy_zeta(self):
        self.assertEqual(float(Float(0).airy_ai()), 0.3550280538878172)
        self.assertEqual(float(Float(0).airy_bi()), 0.6149266274460007)
        self.assertEqual(Float(-2).riemann_zeta(), 0)
        self.assertEqual(Float(0).hurwitz_zeta(2), -1.5)
        self.assertEqual(Float(3).hurwitz_zeta(Float(1, 180)).precision, 180)
        with self.assertRaises(ValueError):
            Float(1).riemann_zeta()

    def test_directed_tails(self):
        x = Float(0.75)
        up, down = RoundingMode.TOWARD_POSITIVE, RoundingMode.TOWARD_NEGATIVE
        for name, args in [
            ("gamma_p", (2,)), ("gamma_q", (2,)),
            ("lower_incomplete_gamma", (2,)), ("upper_incomplete_gamma", (2,)),
            ("incomplete_beta", (2.5, x)), ("regularized_beta", (2.5, x)),
            ("regularized_beta_complement", (2.5, x)),
            ("erf_inv", ()), ("erfc_inv", ()),
        ]:
            func = getattr(x, name)
            lo = func(*args, precision=32, rounding=down)
            hi = func(*args, precision=32, rounding=up)
            self.assertLess(lo, hi)
            self.assertLess(lo, func(*args, precision=64, rounding=RoundingMode.NEAREST))
            self.assertGreater(hi, func(*args, precision=64))
        with self.assertRaises(TypeError):
            x.gamma_p(1, rounding=2)
