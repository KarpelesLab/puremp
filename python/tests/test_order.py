"""Independent order, interpolation, precision and lifetime checks."""
import gc
import pickle
import unittest
from fractions import Fraction

from puremp import Float, FloatMatrix, Rational, RoundingMode
from puremp.stats import (Empirical, kendall_counts, kendall_tau_b, quantile, quantiles,
                          rank_data, spearman_correlation)


class OrderTests(unittest.TestCase):
    def test_finite_arithmetic(self):
        x = Float(-1, 73)
        self.assertEqual(x.lerp(3, 0.25), 0)
        self.assertEqual(x.lerp(3, 2), 7)
        self.assertEqual(x.midpoint(2), 0.5)
        self.assertEqual(Float(9, 110).sqrt_ratio(4), 1.5)
        for source in [Rational(9, 4), "9/4", Fraction(9, 4)]:
            self.assertEqual(Float.sqrt_rational(source, 110), 1.5)
        self.assertEqual(Float.sqrt_rational(2, 3, RoundingMode.TOWARD_NEGATIVE), 1.25)
        with self.assertRaises(ValueError):
            x.sqrt_ratio(0)
        with self.assertRaises(ValueError):
            Float.sqrt_rational(-1)

    def test_quantile_shapes_and_precision(self):
        a = FloatMatrix([[1, 5], [1, 9]], 123)
        qs = FloatMatrix([[0, 1], [0.75, 0.5]])
        got = a.quantiles(qs)
        self.assertEqual(got.precision, 123)
        self.assertEqual(got, FloatMatrix([[1, 9], [6, 3]]))
        self.assertEqual(a.rank_data(), FloatMatrix([[1.5, 3], [1.5, 4]]))
        self.assertEqual(a.quantiles([0.5, 1]), FloatMatrix([[3], [9]]))
        self.assertEqual(quantiles(iter([1, 5, 1, 9]), (i / 4 for i in [2, 0, 3, 2])),
                         (3, 1, 6, 3))
        self.assertEqual(quantiles(a, []), ())
        self.assertEqual(quantile(a, 0.5, method="nearest"), 5)
        self.assertEqual(quantile(a, 0.5, method="lower"), 1)
        self.assertEqual(quantile(a, 0.5, method="higher"), 5)
        self.assertEqual(quantile(a, 0.5, method="midpoint"), 3)
        self.assertEqual(quantile(a, 0.5, 1, rounding=RoundingMode.TOWARD_ZERO), 2)
        tiny = Float.from_exact_string("1p-5000@1")
        self.assertEqual(quantile([-tiny, 3], 0.5, 1), 1)
        self.assertEqual(quantile([1, 3], tiny, 1, method="higher"), 4)

    def test_empirical_owns_inputs(self):
        a = FloatMatrix([[1, 5], [1, 9]], 132)
        e = Empirical(a)
        del a
        gc.collect()
        self.assertEqual(e.values, (1, 1, 5, 9))
        self.assertEqual(e.pmf(1), 0.5)
        self.assertEqual(e.cdf(1), 0.5)
        self.assertEqual(e.sf(5), 0.25)
        self.assertEqual(e.quantile(0.5), 1)
        self.assertEqual(e.quantile(0.5, method="linear"), 3)
        self.assertEqual(e.quantiles([0, 0.5, 1]), (1, 1, 9))
        self.assertEqual(e.isf(0.5), 1)
        self.assertEqual(e.median().precision, 132)
        self.assertEqual(e.median(), 3)
        self.assertEqual(e.interquartile_range(), 5)
        self.assertEqual(e.median_absolute_deviation(), 2)
        self.assertEqual(e.trimmed_mean(1), 3)
        summary = e.five_number_summary()
        with self.assertRaises(TypeError):
            pickle.dumps(e)
        del e
        gc.collect()
        self.assertEqual(summary, (1, 1, 3, 6, 9))
        self.assertEqual(Empirical([1, 3], 2).quantile(0.5).precision, 2)

    def test_rank_statistics(self):
        self.assertEqual(rank_data([3, 3, 4], method="dense"), (1, 1, 2))
        self.assertEqual(rank_data([3, 3, 4], method="ordinal"), (1, 2, 3))
        x, y = [1, 1, 2, 3], [4, 4, 2, 1]
        self.assertEqual(spearman_correlation(x, y), -1)
        self.assertEqual(kendall_tau_b(x, y), -1)
        r = kendall_counts(x, y, precision=193)
        self.assertEqual((r.concordant, r.discordant, r.tied_x, r.tied_y, r.tied_both),
                         (0, 5, 0, 0, 1))
        self.assertEqual(r.tau_a(2), -0.75)
        self.assertEqual(r.tau_b().precision, 193)
        self.assertEqual(r.gamma(), -1)
        self.assertEqual(spearman_correlation([2**220 + i for i in x], y), -1)

    def test_rejections(self):
        with self.assertRaises(ValueError):
            Empirical([])
        with self.assertRaises(ValueError):
            Empirical([1, 2]).trimmed_mean(1)
        with self.assertRaises(ValueError):
            quantiles([1], [1.125])
        with self.assertRaises(ValueError):
            rank_data([1], method="middle")
        with self.assertRaises(ValueError):
            kendall_counts([1, 3, 5], [1, 3])
        with self.assertRaises(ValueError):
            kendall_tau_b([1, 2], [1, 1])
        with self.assertRaises(ValueError):
            spearman_correlation([1, 2], [3, 3])
