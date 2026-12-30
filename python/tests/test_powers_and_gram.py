"""Exact exponents and the increasing branch of the Riemann-Siegel phase."""

import unittest
from unittest.mock import patch

from puremp import Float, Interval, RoundingMode


class ExactExponents(unittest.TestCase):
    def test_signed_and_reduced(self):
        a = Float(-8, 72)
        self.assertEqual(a.powi(-3), -1/512)
        self.assertEqual(a.pow_ratio(-4, 6), 0.25)
        self.assertEqual(a.pow_ratio(2, 6), -2)
        self.assertEqual(a.pow_ratio(2, 6).precision, 72)
        self.assertEqual(Float(-1).powi((1 << 63) - 1), -1)
        self.assertEqual(Float(-1).pow_ratio(-(1 << 63), 1 << 31), 1)
        for mode in RoundingMode:
            self.assertEqual(a.pow_ratio(1, 3, 17, mode), a.rootn(3, 17, mode))
            self.assertEqual(a.powi(2, 17, mode), a.pow(2, 17, mode))

    def test_ranges(self):
        x = Interval(-8, 27, 72)
        y = x.pow_ratio(4, 6)
        self.assertEqual((y.lower, y.upper), (0, 9))
        y = x.pow_ratio(1, 3)
        self.assertEqual((y.lower, y.upper), (-2, 3))
        y = x.powi(2)
        self.assertEqual((y.lower, y.upper), (0, 729))
        z = Interval(2, 2, 80).pow_ratio(-2, 3)
        self.assertLess(z.lower, z.upper)
        self.assertIn(Float(2, 160).pow_ratio(-2, 3), z)
        with self.assertRaises(ValueError):
            x.powi(-1)

    def test_invalid_and_missing(self):
        for x in (Float(-8), Interval(-8, -1)):
            for d in (0, 2):
                with self.assertRaises(ValueError):
                    x.pow_ratio(1, d)
            with self.assertRaises(OverflowError):
                x.pow_ratio(1, 1 << 32)
            with self.assertRaises(OverflowError):
                x.powi(1 << 63)
            with self.assertRaises(TypeError):
                x.powi(0.5)
            with patch.object(x._api, "pow_ratio", None):
                with self.assertRaises(NotImplementedError):
                    x.pow_ratio(1, 3)


class GramPoints(unittest.TestCase):
    def test_increasing_branch(self):
        self.assertEqual(Float.gram_point(0), 17.84559954041086)
        for n in [-1, 0, 1, 667, 3_068_616_521]:
            g = Float.gram_point(n, 160)
            self.assertGreater(g, 9)
            self.assertGreater(g.riemann_siegel_theta_derivative(), 0)
            self.assertEqual(g.riemann_siegel_theta_derivative(),
                             (-g).riemann_siegel_theta_derivative())
            self.assertLess(abs(g.riemann_siegel_theta() - Float.pi(160)*n), Float("1e-33", 160))
            self.assertLess(Float.gram_point(n, 80, RoundingMode.TOWARD_NEGATIVE), g)
            self.assertGreater(Float.gram_point(n, 80, RoundingMode.TOWARD_POSITIVE), g)

    def test_invalid_index(self):
        for n in [-2, 3_068_616_522]:
            with self.assertRaises(ValueError):
                Float.gram_point(n)
        with self.assertRaises(TypeError):
            Float.gram_point(1.5)
        with self.assertRaises(OverflowError):
            Float.gram_point(1 << 63)
