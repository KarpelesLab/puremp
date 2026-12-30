import itertools
import unittest
from fractions import Fraction

from puremp import EulerFactor, Float, RoundingMode, SturmSequence


class TestSturm(unittest.TestCase):
    def test_half_line_counts_and_tarski_signs(self):
        half = Fraction(1, 2)
        s = SturmSequence([1, Fraction(-7, 2), 2, 2])  # (2x - 1)^2 (x + 2) / 2
        for x, expected in ((-3, 0), (-2, 1), (0, 1), (half, 2), (1, 2)):
            self.assertEqual(s.count_real_roots_at_most(x), expected)
            self.assertEqual(s.count_real_roots_greater_than(x), s.real_root_count - expected)
        self.assertEqual(s.tarski_query([half, -1], -2, half), 0)
        self.assertEqual(s.tarski_query([half, -1], -3, half), 1)
        self.assertEqual(s.tarski_query((x for x in [-2, -1]), -2, half), -1)
        self.assertEqual(s.tarski_query([-1], -3, half), -2)
        self.assertEqual(s.tarski_query([-1], half, -3), 0)
        self.assertEqual(s.tarski_query([], -3, half), 0)
        s = SturmSequence([-2, 0, 1])
        self.assertEqual([s.tarski_query([1, -1], *pair) for pair in s.isolate_real_roots()], [1, -1])

    def test_tarski_query_limits(self):
        s = SturmSequence([-1] + [0] * 127 + [1])
        self.assertEqual(s.tarski_query([0] * 23 + [1], 0, 2), 1)
        for q in ([0] * 24 + [1], [1 << 16384], itertools.repeat(1)):
            with self.assertRaises(ValueError):
                s.tarski_query(q, 0, 2)
        with self.assertRaises(TypeError):
            s.tarski_query("1", 0, 2)

    def test_distinct_roots(self):
        s = SturmSequence([1, Fraction(-7, 2), 2, 2])
        self.assertEqual((s.distinct_degree, s.real_root_count), (2, 2))
        self.assertEqual(s.squarefree_part(), (-1, Fraction(3, 2), 1))
        self.assertEqual(s.count_real_roots_in(-2, Fraction(1, 2)), 1)
        self.assertTrue(s.has_all_roots_in(-2, Fraction(1, 2)))
        self.assertFalse(s.has_all_roots_in(1, -1))
        self.assertEqual(s.real_roots(), (-2, 0.5))
        for i, bounds in enumerate(s.isolate_real_roots()):
            self.assertEqual(s.count_real_roots_in(*bounds), 1)
            self.assertEqual(s.isolate_real_root(i), bounds)
        for i in [-1, 2, 2**80]:
            with self.assertRaises(IndexError):
                s.isolate_real_root(i)
            with self.assertRaises(IndexError):
                s.real_root(i)

    def test_rounding_and_limits(self):
        s = SturmSequence(x for x in [-2, 0, 1])
        for mode in RoundingMode:
            expected = Float(2).sqrt(117, mode)
            self.assertEqual(s.real_root(1, 117, mode), expected)
            self.assertEqual(s.real_roots(117, mode)[1], expected)
        with self.assertRaises(ValueError):
            s.real_root(0, 4097)
        with self.assertRaises(ValueError):
            SturmSequence(itertools.repeat(1))
        with self.assertRaises(ValueError):
            SturmSequence([1 << 16384])

    def test_no_real_roots(self):
        for cs, truth in [([], False), ([1], True), ([1, 0, 1], False)]:
            s = SturmSequence(cs)
            self.assertEqual(s.count_real_roots_at_most(0), 0)
            self.assertEqual(s.count_real_roots_greater_than(0), 0)
            self.assertEqual(s.tarski_query([0, 1], -10, 10), 0)
            self.assertEqual(s.has_all_roots_in(-10, 10), truth)
            self.assertEqual(s.real_roots(), ())
            self.assertEqual(s.isolate_real_roots(), ())
            self.assertEqual(s.squarefree_part(), tuple(cs))

    def test_direct_sum_power(self):
        f = EulerFactor([1, -5, 6])
        self.assertEqual(f.direct_sum_power(0).polynomial(), (1,))
        self.assertEqual(f.direct_sum_power(2).polynomial(), f.direct_sum(f).polynomial())

    def test_exact_fraction_interop(self):
        from puremp import Rational
        a = Fraction((1 << 521) + 1, (1 << 127) - 1)
        b = Rational(-5, 12)
        self.assertEqual(Rational(a).as_integer_ratio(), (a.numerator, a.denominator))
        self.assertEqual(a / b, a * Fraction(-12, 5))
        self.assertEqual(b + a, a - Fraction(5, 12))
        self.assertTrue(a > b)
