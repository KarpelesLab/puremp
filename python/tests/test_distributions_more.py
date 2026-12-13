"""Discrete and continuous probability bindings."""
import math
import pickle
import unittest

from puremp import Float, RoundingMode, stats


class ProbabilityTests(unittest.TestCase):
    def test_continuous(self):
        for d, x, expected in [
            (stats.Gamma(1, 2), 4, math.exp(-2)),
            (stats.Beta(2, 2), 0.5, 0.5),
            (stats.Weibull(2, 4), 8, math.exp(-4)),
            (stats.LogNormal(), 1, 0.5),
            (stats.Cauchy(2, 1), 3, 0.25),
            (stats.Logistic(1, 2), 3, 1 / (1 + math.e)),
        ]:
            restored = pickle.loads(pickle.dumps(d))
            self.assertAlmostEqual(float(restored.sf(x, 96)), expected)
            self.assertAlmostEqual(float(d.logsf(x, 96)), math.log(expected))
            self.assertAlmostEqual(float(d.logcdf(x)), math.log1p(-expected))
            self.assertAlmostEqual(float(d.logpdf(x)), math.log(float(d.pdf(x))))
            self.assertLessEqual(d.sf(x, 8, RoundingMode.TOWARD_NEGATIVE),
                                 d.sf(x, 8, RoundingMode.TOWARD_POSITIVE))
        self.assertLess(stats.Normal().logcdf(20), 0)
        self.assertEqual(stats.Exponential(2).logsf(10000), -20000)
        with self.assertRaises(ValueError):
            stats.Beta(0, 1)

    def test_counts(self):
        for d, p in [(stats.Binomial(4, 0.5), 0.375),
                     (stats.Poisson(2), 2 * math.exp(-2)),
                     (stats.NegativeBinomial(1, 0.5), 0.125)]:
            self.assertAlmostEqual(float(d.pmf(2)), p)
            self.assertAlmostEqual(float(d.logpmf(2)), math.log(p))
            self.assertAlmostEqual(float(d.logsf(2)), math.log(float(d.sf(2))))
            self.assertAlmostEqual(float(d.logcdf(2)), math.log(float(d.cdf(2))))
            self.assertAlmostEqual(float(d.cdf(2) + d.sf(2)), 1)
            self.assertEqual(d.quantile(0.5), d.isf(0.5))
            self.assertEqual(d.quantile(0.5), pickle.loads(pickle.dumps(d)).quantile(0.5))
            self.assertEqual(d.pmf(1, 110).precision, 110)
        self.assertEqual(stats.Binomial(4, 0.5).quantile(0.6875), 2)
        self.assertEqual(stats.Binomial(2**64 - 1, 1).quantile(1), 2**64 - 1)
        self.assertEqual(stats.Poisson(Float(0, 100)).pmf(0).precision, 100)
        self.assertEqual(stats.NegativeBinomial(1, 0.5).isf(2**-100), 99)

    def test_invalid_counts(self):
        with self.assertRaises(ValueError):
            stats.Poisson(1).isf(0)
        with self.assertRaises(ValueError):
            stats.Binomial(5, 2)
        with self.assertRaises(OverflowError):
            stats.Poisson(1).pmf(-1)
        with self.assertRaises(OverflowError):
            stats.Binomial(2**64, 0.5)
        with self.assertRaises(TypeError):
            stats.Poisson(1).cdf(1.5)
