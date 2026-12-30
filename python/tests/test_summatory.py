"""Reusable Möbius prefixes and grouped divisor sums."""

import pickle
import unittest
from unittest.mock import patch

from puremp import DirichletSeries as Series, Int, MertensPlan, PowerFreePlan


class Summatory(unittest.TestCase):
    def test_divisors(self):
        self.assertEqual(Series.divisor_count_summatory(10**12), 27_785_452_449_086)
        for k in [0, 1, 5, 6, 12, 64]:
            self.assertEqual(Series.divisor_sigma_summatory(k, 257),
                             Series.divisor_sigma(k, 257).summatory(257))
        with self.assertRaises(ValueError):
            Series.divisor_count_summatory((1 << 48) + 1)
        with self.assertRaises(ValueError):
            Series.divisor_sigma_summatory(513, 0)

    def test_large_and_repeated(self):
        plan = MertensPlan(10**6)
        self.assertEqual(plan.through, 10**6)
        self.assertEqual(plan.mertens_and_totient(10**6), (212, 303_963_552_392))
        self.assertEqual(pickle.loads(pickle.dumps(plan)).through, plan.through)
        for n in [0, 1, 2, 10, 997, 123456, 10**6]:
            a, b = plan.mertens_and_totient(n)
            self.assertIsInstance(a, Int)
            self.assertIsInstance(b, Int)
            self.assertEqual(a, plan.mertens(n))
            self.assertEqual(a, Series.mertens(n))
            self.assertEqual(b, plan.euler_phi_summatory(n))
            self.assertEqual(b, Series.euler_phi_summatory(n))
        del plan
        self.assertEqual((a, b), (212, 303_963_552_392))

    def test_limits(self):
        self.assertEqual(MertensPlan(0).mertens_and_totient(0), (0, 0))
        plan = MertensPlan(100)
        for method in [plan.mertens, plan.mertens_and_totient, plan.euler_phi_summatory]:
            with self.assertRaises(ValueError):
                method(101)
            with self.assertRaises(OverflowError):
                method(-1)
        with self.assertRaises(ValueError):
            MertensPlan(2**40 + 1)
        with self.assertRaises(TypeError):
            Series.mertens(1.5)
        with patch.object(MertensPlan._api, "new", None):
            with self.assertRaises(NotImplementedError):
                MertensPlan(10)


class PowerFreeTests(unittest.TestCase):
    def test_counts(self):
        self.assertEqual(Series.squarefree_count(10**12), 607_927_102_274)
        plan = PowerFreePlan(3, 10**9)
        self.assertEqual(plan.exponent, 3)
        self.assertEqual(plan.through, 10**9)
        self.assertEqual(pickle.loads(pickle.dumps(plan)).count(100), 85)
        for n in [0, 1, 7, 8, 9, 99, 100, 10**9]:
            self.assertEqual(plan.count(n), Series.power_free_count(3, n))
        result = plan.count(plan.through)
        del plan
        self.assertIsInstance(result, Int)
        self.assertEqual(result, 831_907_372)

    def test_full_width(self):
        end = (1 << 64) - 1
        plan = PowerFreePlan((1 << 32) - 1, end)
        self.assertEqual(plan.through, end)
        self.assertEqual(plan.exponent, (1 << 32) - 1)
        self.assertEqual(plan.count(end), end)
        self.assertEqual(Series.power_free_count(63, end), end - 1)
        self.assertEqual(Series.power_free_count(3, end), 15_345_982_395_028_449_439)

    def test_limits(self):
        plan = PowerFreePlan(2, 0)
        self.assertEqual(plan.count(0), 0)
        with self.assertRaises(ValueError):
            plan.count(1)
        for k in (0, 1):
            with self.assertRaises(ValueError):
                PowerFreePlan(k, 1)
            with self.assertRaises(ValueError):
                Series.power_free_count(k, 1)
        with self.assertRaises(OverflowError):
            PowerFreePlan(1 << 32, 1)
        with self.assertRaises(TypeError):
            Series.power_free_count(3.5, 1)
        for method in [plan.count, Series.squarefree_count, lambda n: PowerFreePlan(2, n)]:
            for bad in [-1, 1 << 64]:
                with self.assertRaises(OverflowError):
                    method(bad)
            with self.assertRaises(TypeError):
                method(1.0)
        with patch.object(PowerFreePlan._api, "new", None):
            with self.assertRaises(NotImplementedError):
                PowerFreePlan(2, 10)
