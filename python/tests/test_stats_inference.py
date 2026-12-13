"""Seeded draws, confidence intervals, line fitting and immutable summaries."""

import copy
import pickle
import unittest

from puremp import Float, stats


class InferenceTests(unittest.TestCase):
    def test_sampling(self):
        rng = stats.SeedRng(42)
        self.assertEqual(stats.Normal().sample(rng), stats.Normal().sample(42))
        clone = copy.deepcopy(rng)
        laws = [stats.Normal(), stats.Uniform(), stats.Exponential(), stats.StudentT(3),
                stats.ChiSquared(4), stats.FisherF(2, 5), stats.Gamma(2), stats.Beta(5, 2),
                stats.Weibull(2), stats.LogNormal(), stats.Cauchy(), stats.Logistic(),
                stats.Pareto(1, 2)]
        for law in laws:
            draw = law.sample(rng, precision=75)
            self.assertEqual(draw.precision, 75)
            self.assertEqual(draw, law.sample(clone, 75))
        for law in [stats.Binomial(5, 0.5), stats.Poisson(1), stats.Geometric(0.75),
                    stats.Hypergeometric(10, 4, 3), stats.NegativeBinomial(5, 0.75)]:
            draw = law.sample(rng)
            self.assertIsInstance(draw, int)
            self.assertGreaterEqual(draw, 0)
            self.assertEqual(draw, law.sample(clone))
        law = stats.Multinomial.from_weights(20, [1, 0, 3])
        draw = law.sample(rng)
        self.assertEqual(draw, law.sample(clone))
        self.assertEqual(sum(draw), 20)
        self.assertEqual(draw[1], 0)
        self.assertRaises(OverflowError, stats.SeedRng, -1)
        self.assertRaises(OverflowError, law.sample, 1 << 64)
        self.assertRaises(TypeError, pickle.dumps, rng)

    def test_streaming(self):
        empty = stats.StreamingStats(90)
        self.assertRaises(ValueError, empty.mean)
        left, right = empty.push(1), empty.push(3)
        self.assertRaises(ValueError, left.sample_variance)
        summary = left.merge(right)
        self.assertEqual((empty.count, left.count, summary.count), (0, 1, 2))
        self.assertEqual((summary.min(), summary.mean(), summary.max()), (1, 2, 3))
        self.assertEqual(summary.mean().precision, 90)
        self.assertEqual(summary.variance(), 1)
        self.assertEqual(summary.std_dev(), 1)
        self.assertEqual(summary.sample_variance(), 2)
        self.assertAlmostEqual(float(summary.sample_std_dev()), 2 ** 0.5)
        self.assertRaises(ValueError, left.merge, stats.StreamingStats())
        self.assertRaises(TypeError, left.merge, stats.StreamingCovariance())
        self.assertRaises(TypeError, pickle.dumps, summary)
        paired = stats.StreamingCovariance(90)
        pairs = paired.push(1, 5).merge(paired.push(3, 1))
        self.assertEqual((pairs.covariance(), pairs.sample_covariance()), (-2, -4))
        self.assertEqual((pairs.count, pairs.correlation()), (2, -1))
        self.assertEqual((pairs.x.mean(), pairs.y.mean()), (2, 3))

    def test_regression(self):
        fit = stats.linear_regression(range(3), [1, Float(3, 96), 5])
        self.assertEqual((fit.intercept, fit.slope), (1, 2))
        self.assertEqual((fit.r_squared, fit.residual_sum_squares), (1, 0))
        self.assertEqual(fit.predict(4), 9)
        self.assertEqual(fit.predict(4).precision, 96)
        self.assertEqual(fit.predict(4, precision=80).precision, 80)
        self.assertRaises(ValueError, stats.linear_regression, range(3), [0])
        self.assertRaises(ValueError, stats.linear_regression, [0, 0], [1, 2])
        self.assertRaises(TypeError, pickle.dumps, fit)

    def test_bootstrap(self):
        rng = stats.SeedRng(100)
        clone = copy.copy(rng)
        xs = [0, 1, 3, Float(4, 112)]
        ci = stats.bootstrap_mean_interval(xs, 0.9, 128, rng)
        self.assertLess(ci.lower, 2)
        self.assertGreater(ci.upper, 2)
        self.assertEqual(ci.upper.precision, 112)
        self.assertEqual(ci, stats.bootstrap_mean_interval(xs, 0.9, 128, clone, threads=0))
        self.assertEqual(stats.Uniform().sample(rng), stats.Uniform().sample(clone))
        self.assertEqual(stats.bootstrap_mean_interval([3], 0.95, 4, 42), (3, 3))
        self.assertRaises(ValueError, stats.bootstrap_mean_interval, xs, 1, 32, rng)
        self.assertRaises(ValueError, stats.bootstrap_mean_interval, xs, 0.9, 1, rng)
        self.assertRaises(OverflowError, stats.bootstrap_mean_interval, xs, 0.9, -1, rng)


if __name__ == "__main__":
    unittest.main()
