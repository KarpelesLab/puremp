"""Generalized hypergeometric, spherical Bessel, Struve and erfi bindings."""
import itertools
import unittest

from puremp import Float, RoundingMode


class GeneralizedSpecialTests(unittest.TestCase):
    def test_generalized_series(self):
        x = Float(0.5, 16)
        a = (v for v in (Float(0.25, 96), 0.75, 1.25))
        b = iter((0.5, 2.5))
        value = x.hypergeometric_pfq(a, b)
        self.assertEqual(value.precision, 96)
        self.assertEqual(value, Float("1.12577684043930578196679551700723196387475", 96))
        for m in RoundingMode:
            with self.subTest(mode=m):
                self.assertEqual(x.hypergeometric_pfq([], [], 3, m), x.checked_exp(3, m))
                self.assertEqual(x.hypergeometric_pfq([-2, 2, 1], [2, 1], 8, m), 0.25)
                self.assertEqual(x.hypergeometric_pfq([1] * 64, [1] * 64, 80, m),
                                 x.checked_exp(80, m))

    def test_continuation(self):
        x = Float(-31, 96)
        expected = Float("0.54812608918447741590649510994446093127519", 96)
        self.assertEqual(x.hypergeometric_2f1(0.25, 0.75, 1.5), expected)
        self.assertEqual(x.hypergeometric_pfq([0.25, 0.75], [1.5]), expected)
        self.assertEqual(Float(1).hypergeometric_2f1(1, 1, 3), 2)

    def test_rounded_references(self):
        x = Float(1, 96)
        for method, args, reference in [
            (x.spherical_bessel_j, (2,), "0.06203505201137386110219482093166818804819486"),
            (x.spherical_bessel_y, (2,), "-3.60501756615996895475938017977685020633231"),
            (x.spherical_bessel_i, (2,), "0.07156287012947449209581054011121821281828"),
            (x.spherical_bessel_k, (2,), "4.04504572426822601268532614159443704692298"),
            (x.struve_h, (-2,), "-0.80836172701198049619128167451636317834840"),
            (x.struve_l, (-2,), "-0.37990534854130772798935908341399047266580"),
            (x.erfi, (), "1.65042575879754287602533772956136244389568"),
        ]:
            with self.subTest(method=method.__name__):
                value = method(*args)
                self.assertEqual(value, Float(reference, 96))
                self.assertLess(method(*args, 20, RoundingMode.TOWARD_NEGATIVE), value)
                self.assertGreater(method(*args, 20, RoundingMode.TOWARD_POSITIVE), value)

    def test_invalid_parameters(self):
        x = Float(1)
        with self.assertRaises(ValueError):
            x.hypergeometric_pfq([0], [0])
        with self.assertRaises(ValueError):
            x.hypergeometric_pfq([], itertools.repeat(1))
        with self.assertRaises(TypeError):
            x.hypergeometric_pfq(["1"], [2])
        with self.assertRaises(TypeError):
            x.hypergeometric_pfq([], [], rounding=0)
        with self.assertRaises(OverflowError):
            x.spherical_bessel_j(-1)
        with self.assertRaises(OverflowError):
            x.struve_l(2**63)
        with self.assertRaises(ValueError):
            Float(0).struve_h(-2)
        with self.assertRaises(ValueError):
            Float(-1).spherical_bessel_k(2)
