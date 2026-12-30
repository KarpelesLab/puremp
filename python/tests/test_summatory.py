"""Reusable Möbius prefixes and grouped divisor sums."""

import pickle
import unittest
from unittest.mock import patch

from puremp import DirichletSeries as Series, Int, MertensPlan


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
