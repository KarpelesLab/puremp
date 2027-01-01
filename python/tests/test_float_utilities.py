"""Binary scaling, stable arithmetic, half turns and special functions."""
import math
import unittest

from puremp import Float, FloatMatrix, RoundingMode


class FloatUtilitiesTests(unittest.TestCase):
    def test_signed_logsumexp(self):
        for rounding in RoundingMode:
            x = Float(2, 97)
            logits = [10000, x, 10000]
            v, sign = Float.signed_logsumexp(iter(logits), [1, -1, -1], rounding=rounding)
            self.assertEqual((v, v.precision, sign), (2, 97, -1))
            self.assertIsNone(Float.signed_logsumexp([x, x], [2, -2], threads=0))
            self.assertEqual(Float.weighted_logsumexp([x, 1], [1, -1], 80, rounding),
                             x.logsubexp(1, 80, rounding))
        self.assertIsNone(Float.signed_logsumexp([], []))
        for w in ([-1, 1], [-2, -1], [1], [1, math.inf]):
            with self.assertRaises(ValueError):
                Float.weighted_logsumexp([1, 1], w)
        xs = list(range(128))
        w = [(-1) ** i for i in xs]
        self.assertEqual(Float.signed_logsumexp(xs, w), Float.signed_logsumexp(xs, w, threads=0))

    def test_binary_scaling(self):
        v = Float(-12, 128)
        x, n = v.frexp()
        self.assertEqual((x, n), (-0.75, 4))
        self.assertEqual(x.ldexp(n), v)
        y = x.ldexp(2**63 + 24)
        self.assertEqual(y.frexp(), (x, 2**63 + 24))
        with self.assertRaises(ValueError):
            v.ldexp(2**128)
        with self.assertRaises(TypeError):
            v.ldexp(0.5)

    def test_remainders(self):
        x = Float(7)
        self.assertEqual(x.fmod(2), 1)
        self.assertEqual(x.remainder(2), -1)
        self.assertEqual(x.remquo(-2), (-1, -4))
        self.assertEqual(x.remquo(Float(2, 100))[0].precision, 100)
        with self.assertRaises(ValueError):
            x.remquo(0)

    def test_averages(self):
        matrix = FloatMatrix([[1, 7]], precision=88)
        for name, expected in [("mean", 4), ("mean_square", 25), ("root_mean_square", 5)]:
            op = getattr(Float, name)
            self.assertEqual(op(iter([1, 7]), 80), expected)
            self.assertEqual(getattr(matrix, name)(), expected)
            self.assertEqual(getattr(matrix, name)().precision, 88)
            for bad in ([], [float("inf")]):
                with self.assertRaises(ValueError):
                    op(bad)
        self.assertEqual(Float.root_mean_square([1, 7], 2, RoundingMode.TOWARD_POSITIVE), 6)
        tiny = Float(1, 107).ldexp(-5000)
        self.assertEqual(Float.mean([4, 3.5, tiny], 2), 3)
        self.assertEqual(Float.mean([4, 3.5, -tiny], 2), 2)
        self.assertEqual(Float.mean_square([tiny, 3]).precision, 107)

    def test_reductions(self):
        self.assertEqual(Float.norm([3, 4, 12], 53), 13)
        self.assertEqual(Float.norm([], 80), 0)
        self.assertEqual(Float.weighted_sum([2, 3], [4, 5], 80), 23)
        self.assertEqual(Float.logsumexp([1000, 1000], 96), Float(1000).logaddexp(1000, 96))
        self.assertEqual(Float(0).logsubexp(-1, 125), Float(-1).log1mexp(125))
        self.assertAlmostEqual(float(Float(1000).logsubexp(999, 80)), 1000 + math.log1p(-math.exp(-1)))
        with self.assertRaises(ValueError):
            Float(1).logsubexp(1)
        self.assertAlmostEqual(float(Float(-0.25).log1mexp()), math.log1p(-math.exp(-0.25)))
        self.assertEqual(Float(0).erfcx(), 1)
        with self.assertRaises(ValueError):
            Float.logsumexp([])

    def test_pi(self):
        x = Float(0.25, 90)
        self.assertEqual(x.sin_cospi(), (x.sinpi(), x.cospi()))
        self.assertEqual(Float(0.5).sin_cospi(), (1, 0))
        self.assertEqual(x.tanpi(), 1)
        self.assertEqual(Float(1).atanpi(), 0.25)
        self.assertEqual(Float(1).atan2pi(-1), 0.75)
        self.assertEqual(Float(0).acospi(), 0.5)
        self.assertEqual(Float(-1).asinpi(), -0.5)
        with self.assertRaises(ValueError):
            Float(float("nan")).sin_cospi()

    def test_special(self):
        x = Float(0.5)
        self.assertEqual(x.legendre(2), -0.125)
        self.assertEqual(x.hermite(2), -1)
        self.assertEqual(x.laguerre(1), 0.5)
        self.assertEqual(x.chebyshev_t(3), -1)
        self.assertEqual(x.chebyshev_u(2), 0)
        self.assertEqual(Float(0).dawson(), 0)
        self.assertEqual(Float(0).hypergeometric_0f1(3), 1)
        self.assertEqual(x.hypergeometric_1f1(1, 1), x.exp())
        self.assertEqual(x.hypergeometric_2f1(1, 1, 1), 2)
        self.assertEqual(x.legendre(2, 2, RoundingMode.TOWARD_ZERO), -0.125)
        with self.assertRaises(OverflowError):
            x.legendre(-1)
        with self.assertRaises(ValueError):
            x.hypergeometric_0f1(-1)
