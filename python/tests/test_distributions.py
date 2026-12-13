"""Independent density and tail references with inverse and ownership checks."""

import math
import pickle
import unittest

from puremp import Float, RoundingMode
from puremp.stats import ChiSquared, Exponential, FisherF, Normal, StudentT, Uniform


class DistributionTests(unittest.TestCase):
    def test_reference_values(self):
        # mpmath, evaluated with 90 decimal digits.
        for distribution, density, cdf, survival in [
            (Normal(0.5, 2),
             "0.17603266338214973888734022079825882655515759",
             "0.691462461274013103637704610608337739883602176",
             "0.308537538725986896362295389391662260116397824"),
            (StudentT(4.5),
             "0.1237997749496184692236823407072857542212731",
             "0.89989045717192324008290384433959099059261921",
             "0.10010954282807675991709615566040900940738079"),
            (ChiSquared(4.5),
             "0.145493846404567331880078861475621452428975507",
             "0.123969332460139114679195138024211710184256709",
             "0.876030667539860885320804861975788289815743291"),
            (FisherF(4.5, 7.5),
             "0.267711562849682527194677884718600674354895001",
             "0.704957369754574898823849396797595869003750917",
             "0.295042630245425101176150603202404130996249083"),
        ]:
            for method, expected in [(distribution.pdf, density), (distribution.cdf, cdf),
                                     (distribution.sf, survival)]:
                value = method(1.5, precision=96)
                self.assertEqual(value.precision, 96)
                self.assertEqual(value, Float(expected, 96))

    def test_inverse_and_endpoints(self):
        for dist in [Normal(1, 2), StudentT(5), ChiSquared(3), FisherF(6, 4)]:
            q = Float(0.125, 72)
            self.assertEqual(dist.cdf(dist.quantile(q, 100), 72), q)
            self.assertEqual(dist.sf(dist.isf(q, 100), 72), q)
            self.assertEqual(float(dist.isf(0)), math.inf)
            self.assertEqual(float(dist.quantile(1)), math.inf)
            left = -math.inf if isinstance(dist, (Normal, StudentT)) else 0.
            self.assertEqual(float(dist.quantile(0)), left)
            self.assertEqual(float(dist.isf(1)), left)
            self.assertEqual(pickle.loads(pickle.dumps(dist)).pdf(2), dist.pdf(2))

    def test_small_upper_tails(self):
        dist = Normal()
        self.assertEqual(dist.cdf(15), 1)
        self.assertGreater(dist.sf(15), 0)
        tiny = Float.eval("1e-50", 100)
        self.assertEqual(dist.sf(dist.isf(tiny, 148), 100), tiny)
        self.assertEqual(ChiSquared(2).sf(200, 100), Float(-100, 100).exp())

    def test_precision_and_domain(self):
        dist = StudentT(Float(2.5, 180))
        self.assertEqual(dist.cdf(0).precision, 180)
        self.assertEqual(dist.pdf(Float(2, 200)).precision, 200)
        self.assertEqual(dist.pdf(1, 32).precision, 32)
        for make in [lambda: Normal(1, 0), lambda: ChiSquared(-1),
                     lambda: StudentT(math.nan), lambda: FisherF(3, -1)]:
            with self.assertRaises(ValueError):
                make()
        for method, x in [(dist.isf, -1), (dist.quantile, 2), (dist.pdf, math.inf)]:
            with self.assertRaises(ValueError):
                method(x)
        with self.assertRaises(ValueError):
            dist.pdf(0, 0)

    def test_uniform_and_exponential(self):
        for dist in (Uniform(-2, 5), Exponential(Float(3, 90))):
            q = Float(0.125, 80)
            self.assertEqual(dist.cdf(dist.quantile(q, 100), 80), q)
            self.assertEqual(dist.sf(dist.isf(q, 100), 80), q)
            self.assertEqual(pickle.loads(pickle.dumps(dist)).pdf(2), dist.pdf(2))
        self.assertEqual(Uniform().isf(0.25), 0.75)
        self.assertEqual(Exponential().pdf(0), 1)
        for make in (lambda: Uniform(1, 1), lambda: Exponential(0)):
            with self.assertRaises(ValueError):
                make()

    def test_directed_results(self):
        up = RoundingMode.TOWARD_POSITIVE
        down = RoundingMode.TOWARD_NEGATIVE
        self.assertEqual(Exponential().cdf(1, 3, up), 0.75)
        self.assertEqual(Exponential().cdf(1, 3, down), 0.625)
        self.assertEqual(StudentT(1).sf(1, rounding=up), 0.25)
        self.assertEqual(Uniform(-1, 1).pdf(1, rounding=down), 0.5)
        self.assertEqual(Normal().quantile(0.5, rounding=down), 0)
        self.assertEqual(FisherF(2, 2).isf(0.25, rounding=up), 3)
        self.assertEqual(ChiSquared(2).isf(0.5, 96, up), Float.ln2(96, up) * 2)
        with self.assertRaises(TypeError):
            Exponential().cdf(1, rounding=3)
        with self.assertRaises(ValueError):
            Uniform().isf(-1, rounding=up)
