"""Verified tables, signed Landau sums and both explicit-formula remainders."""
import unittest

from puremp import (ComplexInterval, DirichletCharacter, DirichletSeries, Float,
                    Interval, WeilComparison, ZeroTable)


class Tables(unittest.TestCase):
    def test_positive(self):
        t = ZeroTable.isolate(Interval(0, 30, 96), "1e-20")
        self.assertEqual((len(t), t.precision), (3, 96))
        self.assertEqual(tuple(t), t[:])
        self.assertEqual(t[-1], t[2])
        for j in (-4, 3):
            with self.assertRaises(IndexError):
                _ = t[j]
        reloaded = ZeroTable.from_brackets(x for x in t)
        complete = reloaded.certified_through(Float(30, 90))
        self.assertEqual(tuple(t), tuple(complete))
        self.assertIsNone(reloaded.complete_through)
        self.assertEqual(complete.complete_through, 30)
        self.assertGreater(complete.remaining_reciprocal_mass().lower, 0)
        self.assertEqual(complete.exponential_sum(0).real, Interval(3))
        self.assertTrue(0.38 < complete.landau_sum(2, 30).real.lower < 0.39)
        row = complete.landau_coefficients(2, 4, 30)
        self.assertEqual(len(row), 4)
        self.assertTrue(all(x.imag == Interval(0) for x in row))
        c = complete.compare(6, 5, 512)
        self.assertIsInstance(c, WeilComparison)
        self.assertGreater(c.poles.lower, c.archimedean.upper)
        self.assertEqual(c.primes.real, DirichletSeries.zeta(512).weil_sum(6, 5, 96))
        self.assertEqual(c.zeros.imag, Interval(0))
        self.assertGreater(c.prime_tail, 0)
        self.assertLess(c.zero_tail, t.compare(6, 5, 512).zero_tail)
        x = c.intersection()
        self.assertIsInstance(x, ComplexInterval)
        self.assertEqual(x.real.lower, max(c.arithmetic().real.lower, c.spectral().real.lower))
        self.assertTrue(0.00005849 < x.real.lower <= x.real.upper < 0.00005850)

    def test_exact_coefficient(self):
        from puremp import von_mangoldt, MangoldtCoefficient, RootOfUnity
        c = von_mangoldt(2 ** 63)
        self.assertIsInstance(c, MangoldtCoefficient)
        self.assertEqual((c.index, c.prime, c.power), (2 ** 63, 2, 63))
        self.assertEqual((c.phase, c.source), (RootOfUnity(0, 1), "arithmetic"))
        self.assertTrue(0.6931 < c.enclosure().real.lower < 0.6932)
        x = von_mangoldt(36)
        self.assertEqual((x.prime, x.power, x.phase), (None, 0, 0))
        self.assertEqual(x.enclosure().real, Interval(0))
        with self.assertRaises(ValueError):
            von_mangoldt(0)
        with self.assertRaises(OverflowError):
            von_mangoldt(2 ** 64)
        with self.assertRaises(ValueError):
            x.enclosure(8161)
        chi = DirichletCharacter.from_exponents(5, 4, [None, 0, 1, 3, 2])
        self.assertEqual(chi.von_mangoldt(8).phase, RootOfUnity(3, 4))
        plan = ZeroTable.isolate(Interval(0, 1, 96), "1e-12", character=chi).mangoldt_plan()
        del chi
        self.assertIsNone(plan.recover(8).identify())
        c = plan.resolve(8)
        del plan
        self.assertEqual((c.source, c.phase), ("arithmetic", RootOfUnity(3, 4)))
        self.assertLess(c.enclosure(70).imag.upper, -0.6931)

    def test_recovery(self):
        from puremp import MangoldtPlan, MangoldtRecovery, RootOfUnity
        chi = DirichletCharacter.from_exponents(5, 4, [None, 0, 1, 3, 2])
        t = ZeroTable.isolate(Interval(-128, 128, 96), "1e-17", 8192, character=chi)
        plan = t.certified_through(128).mangoldt_plan()
        self.assertIsInstance(plan, MangoldtPlan)
        self.assertIsNone(t.mangoldt_plan().recover(125).identify_prime_power(5))
        del t, chi
        r = plan.recover(2)
        self.assertIsInstance(r, MangoldtRecovery)
        self.assertEqual(r.index, 2)
        self.assertEqual(plan.suggested_order(2), 20)
        self.assertEqual(plan.resolve(2).source, "spectral")
        self.assertEqual(plan.recover(6).identify().phase, 0)
        self.assertEqual(r.identify().phase, RootOfUnity(1, 4))
        self.assertEqual(r.zero_tail, plan.zero_tail_bound(2, 20))
        self.assertEqual(r.pole.upper, 0)
        self.assertGreater(r.trivial_zeros.lower, 0)
        self.assertLess(r.zeros.imag.upper, 0)
        self.assertFalse(r.certifies_zero())
        self.assertTrue(plan.recover(6, 6).certifies_zero())
        self.assertEqual(plan.recover(5).identify_prime_power(5), 0)
        for m, n in [(0, 2), (1, None), (2, 3), (2, 258)]:
            with self.assertRaises(ValueError):
                plan.recover(m, n)
        with self.assertRaises(OverflowError):
            plan.recover(1 << 64)
        del plan
        self.assertIn(0, r.value.real)
        self.assertIn(1, r.prime_power_coefficient(2).imag)
        self.assertEqual(r.identify_prime_power(2), RootOfUnity(1, 4))
        with self.assertRaises(ValueError):
            r.identify_prime_power(3)

    def test_merge(self):
        t = ZeroTable.isolate(Interval(0, 30, 96), "1e-20")
        subset = ZeroTable.from_brackets(t[::2]).certified_through(16)
        remaining = ZeroTable.from_brackets(t[1::2])
        both = remaining.merged(subset)
        self.assertEqual(tuple(both), tuple(t))
        self.assertEqual(both.complete_through, 16)
        self.assertEqual(both.certified_through(30).complete_through, 30)
        self.assertIsNone(remaining.complete_through)
        self.assertRaises(ValueError, t.merged, subset)
        self.assertRaises(TypeError, t.merged, None)

    def test_signed(self):
        chi = DirichletCharacter.from_exponents(5, 4, [None, 0, 1, 3, 2])
        t = ZeroTable.isolate(Interval(-10, 10, 90), 1e-16, character=chi)
        self.assertEqual(len(t), 4)
        with self.assertRaises(ValueError):
            ZeroTable.from_brackets(t[1:], character=chi).certified_through(10)
        left = ZeroTable.from_brackets(t[:2], character=chi)
        right = ZeroTable.from_brackets(t[2:], character=chi)
        self.assertRaises(ValueError, left.merged, ZeroTable.isolate(Interval(0, 1, 80), 1e-12))
        v = right.merged(left).certified_through(10)
        self.assertEqual(tuple(v), tuple(t))
        del chi
        self.assertGreater(v.landau_sum(2, 10).imag.lower, 0)
        self.assertGreater(v.landau_coefficients(2, 4, 10)[0].imag.lower, 0)
        self.assertEqual(v.landau_coefficients(2, 0, 10), ())
        c = v.compare(3, 4, 512)
        self.assertLess(c.intersection().imag.upper, 0)
        self.assertEqual(c.poles, Interval(0))

    def test_powers(self):
        t = ZeroTable.isolate(Interval(0, 30, 96), "1e-18")
        comparisons = t.compare_powers(3, 2, 8, 128)
        finite = DirichletSeries.zeta(128).weil_sums(3, 2, 8, 96)
        self.assertEqual(len(comparisons), 7)
        self.assertEqual(tuple(x.primes.real for x in comparisons), finite)
        for i, x in enumerate(comparisons):
            target = t.compare(3, 2 + i, 128).intersection()
            self.assertLessEqual(target.real.lower, x.intersection().real.upper)
            self.assertLessEqual(x.intersection().real.lower, target.real.upper)
        with self.assertRaises(ValueError):
            t.compare_powers(3, 4, 3, 128)
        with self.assertRaises(ValueError):
            DirichletSeries.zeta(128).weil_sums(3, 1, 257)

    def test_errors(self):
        t = ZeroTable.isolate(Interval(0, 10), 1e-12)
        self.assertEqual(len(t), 0)
        for brackets in ((), (Interval(1),), [Interval(1)] * 131073):
            with self.assertRaises(ValueError):
                ZeroTable.from_brackets(brackets)
        with self.assertRaises(TypeError):
            ZeroTable.from_brackets([1])
        with self.assertRaises(TypeError):
            ZeroTable.isolate(Interval(1), 1e-12, character=1)
        with self.assertRaises(OverflowError):
            t.landau_sum(1 << 64, 1)
        with self.assertRaises(ValueError):
            t.landau_coefficients(6, 1, 1)
        with self.assertRaises(ValueError):
            t.compare(1, 2, 16)
        with self.assertRaises(ValueError):
            t.certified_through(16)
        with self.assertRaises(ValueError):
            ZeroTable.isolate(Interval(-2, 2), 1e-12)
