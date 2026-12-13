"""Numerical bindings with explicit precision and checked domains."""
import math
import unittest

from puremp import Float, RoundingMode


class ScalarTests(unittest.TestCase):
    def test_elementary(self):
        x = Float(0.25, 100)
        for name in ("exp2", "expm1", "log2", "log1p", "asin", "acos", "atan",
                     "sinh", "cosh", "tanh", "asinh", "atanh", "erf", "erfc"):
            expected = 2 ** 0.25 if name == "exp2" else getattr(math, name)(0.25)
            self.assertAlmostEqual(float(getattr(x, name)()), expected)
        self.assertEqual(x.pow(2), x ** 2)
        self.assertEqual(Float(3).hypot(Float(4, 120)).precision, 120)
        self.assertEqual(Float(1).atan2(1), Float.pi() / 4)
        self.assertEqual(Float(1).acosh(), 0)
        self.assertEqual(Float(2).cospi(), 1)
        self.assertEqual(Float(0.5).sinpi(), 1)
        self.assertEqual(Float(1.25, 3).fma(1.25, -1.5), 0.0625)
        self.assertLess(x.atan(10, RoundingMode.TOWARD_NEGATIVE),
                        x.atan(10, RoundingMode.TOWARD_POSITIVE))
        with self.assertRaises(ValueError):
            Float(2).asin()
        with self.assertRaises(TypeError):
            x.hypot("1")

    def test_distributions(self):
        one = Float(1, 128)
        t = Float(0.5)
        self.assertEqual(t.erf_inv(140).erf(128), t)
        self.assertEqual(t.erfc_inv(140).erfc(128), t)
        self.assertEqual(one.gamma_q(100), Float(-100, 128).exp())
        self.assertEqual(one.gamma_p(1), one.lower_incomplete_gamma(1))
        self.assertEqual(one.gamma_q(1), one.upper_incomplete_gamma(1))
        self.assertEqual(one.regularized_beta(2, t), 0.75)
        self.assertEqual(one.regularized_beta_complement(2, t), 0.25)
        self.assertEqual(one.incomplete_beta(2, t), 0.375)
        with self.assertRaises(ValueError):
            one.gamma_q(-1)
