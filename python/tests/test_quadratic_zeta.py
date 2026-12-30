"""Quadratic fields, ideal norms and Dedekind zeta functions."""

import copy
import pickle
import unittest
from unittest.mock import patch

from puremp import (Complex, DirichletCharacter, DirichletSeries, EulerFactor,
                    Float, Int, QuadraticIdealPlan, QuadraticZeta, Rational, RoundingMode)


class QuadraticFields(unittest.TestCase):
    def test_ideal_norms(self):
        k = QuadraticZeta(-4)
        self.assertEqual(k.discriminant, -4)
        self.assertEqual(k.character, DirichletCharacter.quadratic(-4))
        self.assertEqual(k.euler_factor(2), EulerFactor([1, -1]))
        self.assertEqual(k.euler_factor(3), EulerFactor([1, 0, -1]))
        self.assertEqual(k.euler_factor(5), EulerFactor([1, -2, 1]))
        self.assertEqual(k.summatory(0), 0)
        self.assertEqual(k.summatory(10), 9)
        for d in (-4, -163, 5, 8):
            k = QuadraticZeta(d)
            a = k.coefficients(100)
            zeta = DirichletSeries.zeta(100)
            self.assertEqual(a, zeta * zeta.twist(k.character))
            self.assertEqual(a.summatory(100), k.summatory(100))

    def test_shared_ideal_counts(self):
        field = QuadraticZeta(-4)
        plan = QuadraticIdealPlan(field, 1 << 56)
        del field
        self.assertEqual(plan.discriminant, -4)
        self.assertEqual(plan.through, 1 << 56)
        self.assertEqual(plan.summatory(0), 0)
        self.assertEqual(plan.summatory(10), 9)
        self.assertEqual(pickle.loads(pickle.dumps(plan)).summatory(10**10 + 7), 7_853_981_374)
        count = plan.summatory((1 << 48) + 1)
        del plan
        self.assertIsInstance(count, Int)
        self.assertEqual(count, 221_069_929_749_819)

    def test_ideal_plan_limits(self):
        field = QuadraticZeta(5)
        with self.assertRaises(TypeError):
            QuadraticIdealPlan(5, 100)
        with self.assertRaises(ValueError):
            QuadraticIdealPlan(field, (1 << 56) + 1)
        plan = QuadraticIdealPlan(field, 0)
        with self.assertRaises(ValueError):
            plan.summatory(1)
        for f in [plan.summatory, lambda n: QuadraticIdealPlan(field, n)]:
            with self.assertRaises(TypeError):
                f(1.25)
            for n in [-1, 1 << 64]:
                with self.assertRaises(OverflowError):
                    f(n)
        with patch.object(QuadraticIdealPlan._api, "new", None):
            with self.assertRaises(NotImplementedError):
                QuadraticIdealPlan(field, 100)

    def test_factored_ideal_norms(self):
        k = QuadraticZeta(-4)
        count = k.coefficient_from_prime_powers
        self.assertEqual(count([]), 1)
        self.assertEqual(count([(3, 11)]), 0)
        self.assertEqual(count(iter([(2, 7), (3, 2), (5, 9)])), 10)
        largest = 18446744073709551557
        result = count([(largest, (1 << 64) - 1)])
        self.assertIsInstance(result, Int)
        self.assertEqual(result, 1 << 64)
        self.assertEqual(QuadraticZeta(-7).coefficient_from_prime_powers([(largest, 1)]), 0)
        for pairs in ([(2, 0)], [(5, 1), (5, 2)], [(5, 1), (3, 2)], [(3, 1), (9, 1)], [(2,)]):
            with self.assertRaises(ValueError):
                count(pairs)
        for pair in ((2, -1), (-2, 1), (5, 1 << 64), (1 << 64, 2)):
            with self.assertRaises(OverflowError):
                count([pair])
        with self.assertRaises(TypeError):
            count([(5, 1.5)])
        with patch.object(QuadraticZeta._api, "coefficient_from_prime_powers", None):
            with self.assertRaises(NotImplementedError):
                count([(5, 1)])

    def test_special_values(self):
        k = QuadraticZeta(-4)
        self.assertEqual(k.zeta_at_nonpositive(0), Rational(-1, 4))
        self.assertEqual(QuadraticZeta(5).zeta_at_nonpositive(1), Rational(1, 30))
        self.assertEqual(k.finite_part(), 0.6462454398948133)
        self.assertEqual(k.euler_kronecker(), 0.8228252496788471)
        for mode in RoundingMode:
            self.assertEqual(k.residue(113, mode), Float.pi(113, mode) / 4)
            self.assertEqual(k.xi(0, 89, mode), k.xi(1, 89, mode))
            self.assertEqual(k.xi(1, 89, mode), 0.25)
            self.assertEqual(QuadraticZeta(5).zeta(-1, 71, mode), Float(Rational(1, 30), 71, mode))
            self.assertEqual(QuadraticZeta(5).zeta_derivative(-2, 71, mode), 0)

    def test_real_and_complex(self):
        k = QuadraticZeta(-4)
        self.assertIsInstance(k.zeta(2), Float)
        self.assertIsInstance(k.zeta_derivative(2j), Complex)
        self.assertEqual(k.zeta(2), 1.506703009922985)
        self.assertEqual(k.zeta_derivative(2), -0.7245670117974873)
        self.assertEqual(k.zeta(1.25 + 0.75j), 0.9917771307393388 - 0.8814529803299113j)
        self.assertEqual(k.zeta_derivative(1.25 + 0.75j), 1.084103110338573 + 0.7281234714238042j)
        self.assertEqual(k.zeta(Float(2, 103)).precision, 103)
        self.assertEqual(k.zeta_derivative(Complex(2j, precision=113)).precision, 113)
        self.assertEqual(k.completed_zeta(-2), k.completed_zeta(3))
        self.assertEqual(k.xi(0.5 + 3j).imag, 0)
        self.assertEqual(k.xi(1.5 + 3j, 89), k.xi(-0.5 - 3j, 89))

    def test_completed_derivatives(self):
        k = QuadraticZeta(-4)
        self.assertEqual(k.completed_zeta_derivative(1+1j), 0.5019301420152659 - 0.24552667201393827j)
        self.assertEqual(k.xi_derivative(1+1j), 0.018688930499952763 + 0.047954234704899235j)
        self.assertEqual(k.xi_derivative(0), -0.0252199247319785)
        self.assertEqual(k.xi_derivative(1), 0.0252199247319785)
        for field in (k, QuadraticZeta(5)):
            for op in (field.completed_zeta_derivative, field.xi_derivative):
                self.assertEqual(op(0.5), 0)
                self.assertEqual(op(0.5 + 2j).real, 0)
                self.assertEqual(op(-2, 87, RoundingMode.TOWARD_NEGATIVE),
                                 -op(3, 87, RoundingMode.TOWARD_POSITIVE))
                self.assertEqual(op(Complex(0.5, 3, 104)).precision, 104)
            for x in (0, 1):
                with self.assertRaises(ValueError):
                    field.completed_zeta_derivative(x)

    def test_ownership_and_errors(self):
        k = QuadraticZeta(5)
        self.assertIs(copy.copy(k), k)
        self.assertEqual(pickle.loads(pickle.dumps(k)), k)
        self.assertNotEqual(k, QuadraticZeta(-4))
        for d in (0, 1, 2, 9, -12, 65537):
            with self.assertRaises(ValueError):
                QuadraticZeta(d)
        for op, arg in ((k.euler_factor, 6), (k.summatory, 1 << 49),
                        (k.coefficients, 1 << 21), (k.zeta_at_nonpositive, 513),
                        (k.zeta, 1), (k.zeta_derivative, 1), (k.completed_zeta, 0),
                        (k.completed_zeta, 1), (k.residue, 0)):
            with self.assertRaises(ValueError):
                op(arg)
        with self.assertRaises(OverflowError):
            QuadraticZeta(1 << 63)
        with self.assertRaises(OverflowError):
            k.summatory(-1)
        with self.assertRaises(TypeError):
            k.zeta("2")
        with patch.object(QuadraticZeta._api, "new", None):
            with self.assertRaises(NotImplementedError):
                QuadraticZeta(5)
        with patch.object(QuadraticZeta._api, "value", None):
            with self.assertRaises(NotImplementedError):
                k.zeta(2)
