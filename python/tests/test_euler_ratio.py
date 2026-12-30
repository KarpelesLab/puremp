import itertools
import pickle
import unittest

from puremp import DirichletSeries, EulerFactor, EulerProductPlan, EulerRatio


class RatioTests(unittest.TestCase):
    def test_reduction(self):
        zeta = EulerFactor([1, -1])
        f = zeta.quotient(zeta.substitute_power(2))
        self.assertEqual(f, EulerRatio([1, 0, -1], [1, -1]))
        self.assertEqual(f.reduced(), EulerRatio([1, 1], [1]))
        self.assertNotEqual(f, f.reduced())
        self.assertEqual(pickle.loads(pickle.dumps(f)), f)
        self.assertEqual(f.coefficients(4), (1, 1, 0, 0, 0))
        self.assertEqual(f.power_sums(4), (-1, 1, -1, 1, -1))
        self.assertEqual(f.reciprocal().to_euler_factor(), EulerFactor([1, 1]))
        with self.assertRaises(ValueError):
            f.to_euler_factor()

    def test_reconstruction_and_arithmetic(self):
        a = EulerRatio([1, 1], [1, -1])
        b = EulerRatio([1, 2], [1, -5, 6])
        self.assertEqual(EulerRatio.from_coefficients(iter(a.coefficients(9)), 1, 1), a)
        self.assertEqual(EulerRatio.from_power_sums(b.power_sums(9), 1, 2), b)
        self.assertEqual((a * b / a).reduced(), b)
        self.assertEqual(a.coefficient(2**64 - 1), 2)
        self.assertEqual(a.substitute_power(2).coefficient(2**64 - 1), 0)
        self.assertEqual(a.scale_parameters(-3).coefficient(9), 2 * (-3)**9)
        for j in range(13):
            self.assertEqual(b.base_change(3).power_sum(j), b.power_sum(3 * j))
            self.assertEqual(a.tensor(b).power_sum(j), a.power_sum(j) * b.power_sum(j))
        for f in [lambda: EulerRatio([1], [2]),
                  lambda: EulerRatio(itertools.repeat(1), [1]),
                  lambda: EulerRatio.from_coefficients([1, 2, 5], 1, 1),
                  lambda: EulerRatio.from_power_sums([1, 2, 4, 9], 1, 1)]:
            with self.assertRaises(ValueError):
                f()

    def test_euler_product(self):
        primes = [2, 3, 5, 7]
        f = EulerRatio([1, 1], [1])
        plan = EulerProductPlan(10)
        series = plan.expand_ratios((p, f) for p in primes)
        self.assertEqual(series, DirichletSeries.from_euler_ratios(10, [(p, f) for p in primes]))
        self.assertEqual(series.summatory(10), 7)
        self.assertEqual(DirichletSeries.from_euler_ratios(1, []).coefficients(), (1,))
        with self.assertRaises(ValueError):
            plan.expand_ratios([(2, f), (3, f)])
        with self.assertRaises(TypeError):
            plan.expand_ratios([(2, EulerFactor([1]))])
