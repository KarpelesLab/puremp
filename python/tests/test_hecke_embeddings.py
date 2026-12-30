"""Certified real values of normalized Hecke eigenforms."""

import pickle
import unittest

from puremp import Float, HeckeEigenforms, HeckeEmbeddings, Interval, ModularFormBasis, RoundingMode


class RealEmbeddings(unittest.TestCase):
    def test_weight_24_and_independent_lifetimes(self):
        forms = HeckeEigenforms(24, 2)
        plan = forms.real_embeddings()
        del forms
        self.assertIsInstance(plan, HeckeEmbeddings)
        self.assertEqual((plan.weight, plan.dimension, plan.through, plan.precision), (24, 2, 2, 53))
        roots = plan.conjugates(2)
        coefficients = plan.conjugates(3)
        box = plan.coefficient_interval(1, 3)
        self.assertEqual(roots, (plan.eigenvalue(0), plan.eigenvalue(1)))
        self.assertEqual(coefficients, (plan.coefficient(0, 3), plan.coefficient(1, 3)))
        del plan
        self.assertTrue(all(isinstance(x, Float) and x.precision == 53 for x in roots + coefficients))
        self.assertEqual(roots, (-4016.351171716245, 5096.3511717162455))
        self.assertEqual(coefficients, (388444.85624237976, -48964.85624237977))
        self.assertIsInstance(box, Interval)
        self.assertIn(coefficients[1], box)

    def test_rounding_ties(self):
        plan = HeckeEmbeddings(HeckeEigenforms(12, 1), precision=5)
        self.assertEqual(plan.conjugates(0), (0,))
        self.assertEqual(plan.conjugates(1), (1,))
        self.assertEqual(plan.eigenvalue(0), -24)
        for mode in RoundingMode:
            self.assertEqual(plan.coefficient(0, 3, mode), Float(252, 5, mode))
            self.assertEqual(plan.conjugates(3, mode), (Float(252, 5, mode),))
        self.assertEqual(plan.coefficient(0, 3), 256)
        self.assertEqual(plan.coefficient_interval(0, 3), Interval(248, 256, 5))
        self.assertEqual(plan.coefficient(0, 2**17), Float(14424036051134190424902598656, 5))

    def test_trace_and_round_trip(self):
        basis = ModularFormBasis(120, 10)
        plan = basis.cusp_eigenforms().real_embeddings(128)
        copy = pickle.loads(pickle.dumps(plan))
        self.assertEqual(copy.precision, 128)
        self.assertEqual(copy.conjugates(11), plan.conjugates(11))
        for n in (2, 3, 11):
            down = plan.conjugates(n, RoundingMode.TOWARD_NEGATIVE)
            up = plan.conjugates(n, RoundingMode.TOWARD_POSITIVE)
            boxes = [copy.coefficient_interval(i, n) for i in range(plan.dimension)]
            self.assertEqual(tuple(b.lower for b in boxes), down)
            self.assertEqual(tuple(b.upper for b in boxes), up)
            self.assertIn(basis.cusp_hecke_trace(n), sum(boxes))

    def test_bounds(self):
        forms = HeckeEigenforms(24, 2)
        with self.assertRaises(TypeError):
            HeckeEmbeddings(24)
        for bits in (0, 4097):
            with self.assertRaises(ValueError):
                forms.real_embeddings(bits)
        plan = forms.real_embeddings()
        for op, args in ((plan.eigenvalue, (2,)), (plan.coefficient, (2, 1)),
                         (plan.coefficient_interval, (2, 1)), (plan.conjugates, (65537,))):
            with self.assertRaises(ValueError):
                op(*args)
        with self.assertRaises(OverflowError):
            plan.coefficient(0, -1)
        with self.assertRaises(OverflowError):
            plan.eigenvalue(-1)
        with self.assertRaises(TypeError):
            plan.conjugates(3, 0)
        with self.assertRaises(TypeError):
            plan.coefficient(0, 1, "up")
