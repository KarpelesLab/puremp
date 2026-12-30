"""Exact normalized eigenforms, trace forms and isolated Fourier coefficients."""

import pickle
import unittest

from puremp import (
    DirichletSeries, HeckeEigenforms, Int, LevelOneCuspForm, Matrix, ModularFormBasis, Rational,
)


class TraceForms(unittest.TestCase):
    def test_consecutive_traces(self):
        b = ModularFormBasis(24, 2)
        traces = b.cusp_hecke_traces(24)
        self.assertIsInstance(traces, DirichletSeries)
        self.assertEqual(traces.through, 24)
        self.assertEqual(tuple(traces), tuple(b.cusp_hecke_trace(m) for m in range(1, 25)))
        self.assertEqual(tuple(b.cusp_hecke_traces(0)), ())
        self.assertEqual(tuple(ModularFormBasis(14, 0).cusp_hecke_traces(2)), (0, 0))
        with self.assertRaises(ValueError):
            b.cusp_hecke_traces(65537)
        with self.assertRaises(OverflowError):
            b.cusp_hecke_traces(-1)
        del b
        self.assertEqual(traces[3], 339480)

    def test_trace_forms_and_products(self):
        b = ModularFormBasis(24, 2)
        trace = b.cusp_trace_form()
        self.assertIsInstance(trace, LevelOneCuspForm)
        self.assertEqual(trace.weight, 24)
        self.assertEqual(trace.coefficient(0), 0)
        self.assertIsInstance(trace.coefficient(1), Rational)
        for m in (1, 2, 3, 6, 24):
            self.assertEqual(trace.coefficient(m), b.cusp_hecke_trace(m))
            self.assertEqual(trace.hecke(m).coefficient(6), b.cusp_hecke_product_trace(m, 6))
        moments = b.cusp_hecke_power_traces(2, 2)
        self.assertEqual(moments, (2, 1080, 42103872))
        self.assertTrue(all(isinstance(x, Int) for x in moments))
        self.assertEqual(moments[2], b.cusp_hecke_product_trace(2, 2))
        self.assertEqual(moments[2], b.cusp_hecke_trace(4) + 2**24)
        self.assertEqual(b.cusp_hecke_power_traces(1, 0), (2,))

    def test_empty_spaces_and_bounds(self):
        b = ModularFormBasis(14, 0)
        self.assertEqual(b.cusp_trace_form().coefficient(1), 0)
        self.assertEqual(b.cusp_hecke_power_traces(2, 3), (0, 0, 0, 0))
        self.assertEqual(b.cusp_hecke_product_trace(65536, 65536), 0)
        with self.assertRaises(ValueError):
            b.cusp_eigenforms()
        with self.assertRaises(ValueError):
            ModularFormBasis(11, 0).cusp_trace_form()
        with self.assertRaises(ValueError):
            b.cusp_hecke_product_trace(65537, 1)
        with self.assertRaises(ValueError):
            b.cusp_hecke_power_traces(1, 65537)
        with self.assertRaises(ValueError):
            b.cusp_hecke_power_traces(0, 1)
        with self.assertRaises(OverflowError):
            b.cusp_hecke_product_trace(2, -1)


class NormalizedEigenforms(unittest.TestCase):
    def test_weight_twenty_four(self):
        family = ModularFormBasis(24, 2).cusp_eigenforms()
        self.assertIsInstance(family, HeckeEigenforms)
        self.assertEqual((family.weight, family.dimension, family.through), (24, 2, 2))
        self.assertEqual(family.polynomial(), (-20468736, -1080, 1))
        self.assertEqual(family.denominator(), (-1080, 2))
        self.assertEqual(family.coefficient_numerator(3), (-2176311456, 339480))
        table = family.coefficient_numerators()
        coords = family.coordinate_numerators()
        self.assertIsInstance(table, Matrix)
        self.assertEqual(table.shape, (3, 2))
        self.assertEqual(coords.shape, (2, 2))
        self.assertEqual(coords[0], family.denominator())
        self.assertEqual(coords[1], (41689152, -312))
        for n in range(3):
            self.assertEqual(family.coefficient_numerator(n), table[n])
        restored = pickle.loads(pickle.dumps(family))
        self.assertEqual(restored.coefficient_numerator(11), family.coefficient_numerator(11))
        del family
        self.assertEqual(table[0], (0, 0))
        self.assertEqual(table[2], (40937472, 1080))

    def test_high_index_with_small_prime_factors(self):
        family = HeckeEigenforms(12, 1)
        delta = LevelOneCuspForm.discriminant()
        self.assertEqual(family.polynomial(), (24, 1))
        self.assertEqual(family.denominator(), (1,))
        self.assertEqual(family.coefficient_numerator(0), (0,))
        self.assertEqual(family.coefficient_numerator(6), (-6048,))
        self.assertEqual(delta.coefficient(2**17), 14424036051134190424902598656)
        self.assertEqual(family.coefficient_numerator(2**17), (delta.coefficient(2**17),))
        for fn in (family.coefficient_numerator, delta.coefficient):
            with self.assertRaises(ValueError):
                fn(65537)
            with self.assertRaises(OverflowError):
                fn(-1)
            with self.assertRaises(OverflowError):
                fn(2**128)
            with self.assertRaises(TypeError):
                fn(1.5)
