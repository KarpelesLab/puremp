"""Maximum likelihood estimates and vector count probabilities."""
import math
import pickle
import unittest

from puremp import Float, RoundingMode, stats


class FittingTests(unittest.TestCase):
    def test_continuous(self):
        xs = [1, 2, 3, 4, 9]
        for model, data, expected in [
            (stats.Normal, [1, 3], (2, 1)),
            (stats.Uniform, xs, (1, 9)),
            (stats.Exponential, xs, (5 / 19,)),
            (stats.StudentT, xs, (0.752077054477873,)),
            (stats.ChiSquared, xs, (3.875722704785875,)),
            (stats.Weibull, xs, (1.459998672487546, 4.227164091902503)),
            (stats.Cauchy, xs, (2.712537198591841, 1.188502926167215)),
            (stats.Logistic, xs, (3.336642199463923, 1.525746448492089)),
            (stats.LogNormal, [1, 4], (math.log(2), math.log(2))),
            (stats.Pareto, [1, 2, 4], (1, 1 / math.log(2))),
            (stats.FisherF, [0.125, 0.5, 1, 2, 8, 2], (3.184952400088404, 3.075361522360747)),
            (stats.Beta, [k / 16 for k in xs], (1.533020917797346, 4.798211180753037)),
        ]:
            with self.subTest(model=model):
                estimator = model.fit_mle(iter(data), precision=80)
                self.assertIsInstance(estimator, model)
                self.assertEqual(len(estimator.parameters), len(expected))
                for fitted, value in zip(estimator.parameters, expected):
                    self.assertAlmostEqual(float(fitted), value)
                    self.assertEqual(fitted.precision, 80)
                restored = pickle.loads(pickle.dumps(estimator))
                self.assertEqual(restored.parameters, estimator.parameters)
        shape, scale = stats.Gamma.fit_mle(xs, 80).parameters
        self.assertAlmostEqual(float(shape * scale), 19 / 5)
        self.assertEqual(stats.Pareto(1, 2).sf(2), 0.25)
        self.assertEqual(stats.Pareto(1, 2).quantile(0.75), 2)
        x = Float(2**90 + 1, 112)
        self.assertEqual(stats.Normal.fit_mle([x - 1, x + 1]).parameters[0], x)

    def test_counts(self):
        counts = [1, 2, 3]
        for law, expected in [
            (stats.Binomial.fit_mle(4, counts), (4, 0.5)),
            (stats.Poisson.fit_mle(counts), (2,)),
            (stats.NegativeBinomial.fit_mle(2, counts), (2, 0.5)),
            (stats.Geometric.fit_mle([0, 1, 2]), (0.5,)),
            (stats.Hypergeometric.fit_mle(10, 5, [0, 5]), (10, 5, 5)),
        ]:
            self.assertEqual(law.parameters, expected)
            restored = pickle.loads(pickle.dumps(law))
            self.assertEqual(law.pmf(1), restored.pmf(1))
        n = 2**64 - 1
        self.assertEqual(stats.Hypergeometric.fit_mle(n, 1, [1]).parameters, (n, n, 1))
        self.assertEqual(stats.Geometric(0.5).isf(2**-100), 99)
        self.assertEqual(stats.Hypergeometric(10, 5, 3).quantile(0.5), 1)

    def test_multinomial(self):
        law = stats.Multinomial(3, [0.5, 0.25, 0.25])
        self.assertEqual(law.trials, 3)
        self.assertEqual(law.pmf([1, 1, 1]), 0.1875)
        self.assertEqual(law.pmf([1, 1, 2]), 0)
        self.assertAlmostEqual(float(law.logpmf([1, 1, 1])), math.log(0.1875))
        counts = (1, 2, 0)
        for law in (stats.Multinomial.fit_mle(counts), stats.Multinomial.from_weights(3, counts)):
            self.assertEqual(law.probabilities(100), (Float(1, 100) / 3, Float(2, 100) / 3, 0))
            self.assertEqual(law.pmf(counts, 128), Float(4, 128) / 9)
            self.assertEqual(law.pmf(counts, 128), pickle.loads(pickle.dumps(law)).pmf(counts, 128))
            self.assertLess(law.pmf(counts, 16, RoundingMode.TOWARD_NEGATIVE),
                            law.pmf(counts, 16, RoundingMode.TOWARD_POSITIVE))

    def test_invalid_inputs(self):
        for operation in (
            lambda: stats.Beta.fit_mle([0, 1]),
            lambda: stats.Gamma.fit_mle([2, 2]),
            lambda: stats.Normal.fit_mle([]),
            lambda: stats.Exponential.fit_mle([2], 0),
            lambda: stats.Poisson.fit_mle([]),
            lambda: stats.Binomial.fit_mle(3, [4]),
            lambda: stats.Hypergeometric(3, 4, 2),
            lambda: stats.Multinomial(2, [0.5]),
            lambda: stats.Multinomial.fit_mle([0, 0]),
            lambda: stats.Multinomial.from_weights(2, [1, 1]).pmf([2]),
        ):
            with self.assertRaises(ValueError):
                operation()
        with self.assertRaises(OverflowError):
            stats.Geometric.fit_mle([-1, 0])
        with self.assertRaises(TypeError):
            stats.Multinomial.fit_mle([0.5, 1])
