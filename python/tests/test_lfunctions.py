"""Exact coefficient and certified L-function examples."""

import copy
import ctypes
import pickle
import unittest
from unittest.mock import patch

from puremp import Complex, DirichletCharacter, Float, Rational, RoundingMode


class Characters(unittest.TestCase):
    def setUp(self):
        self.beta = DirichletCharacter.quadratic(-4)
        self.quartic = DirichletCharacter.from_exponents(5, 8, iter([None, 0, 2, 6, 4]))

    def test_arithmetic(self):
        chi = self.quartic
        self.assertEqual((chi.modulus, chi.conductor, chi.order, chi.parity), (5, 5, 4, 1))
        self.assertTrue(chi.is_primitive)
        self.assertFalse(chi.is_real)
        self.assertEqual([chi.exponent(n) for n in range(5)], [None, 0, 1, 3, 2])
        self.assertEqual(chi(7), 1j)
        self.assertEqual(chi(-2), -1j)
        self.assertEqual(chi.value(10**200 + 2, 96).precision, 96)
        self.assertEqual(chi**2, DirichletCharacter.quadratic(5))
        self.assertTrue((chi * chi.conjugate()).is_principal)
        self.assertEqual(chi**0, DirichletCharacter.principal(5))
        self.assertEqual((chi * self.beta).modulus, 20)
        self.assertEqual(self.beta.real_value(-1), -1)
        induced = self.beta.induce(8)
        self.assertEqual(induced.conductor, 4)
        self.assertFalse(induced.is_primitive)
        self.assertEqual(induced.primitive(), self.beta)
        self.assertNotEqual(induced, self.beta)

    def test_exact_values(self):
        self.assertEqual(self.beta.l_at_nonpositive(2), Rational(-1, 2))
        self.assertEqual(self.quartic.l_at_nonpositive_coefficients(0),
                         tuple(Rational(n, 10) for n in (3, 1, -3, -1)))
        self.assertEqual(self.quartic.jacobi_sum_coefficients(self.quartic), (0, 0, 1, 2))
        self.assertEqual(self.quartic.jacobi_sum(self.quartic), -1 - 2j)
        self.assertEqual(self.beta.gauss_sum(), 2j)
        self.assertEqual(self.beta.induce(8).gauss_sum_at(-2), -4j)
        self.assertEqual(self.beta.root_number(), 1)
        self.assertEqual(DirichletCharacter.quadratic(-3).induce(9).completed_l(
            0, 137, RoundingMode.AWAY_FROM_ZERO), 1)

    def test_analytic(self):
        self.assertIsInstance(self.beta.l(1), Float)
        self.assertEqual(self.beta.l(1), 0.7853981633974483)
        self.assertEqual(self.beta.l_derivative(1), 0.19290131679691244)
        self.assertEqual(self.beta.l_derivative(1+1j), 0.14236225385734774 - 0.15031441647989063j)
        self.assertEqual(self.beta.completed_l(1), 1)
        self.assertEqual(self.beta.l(Complex(1+1j, precision=115)), Complex(1+1j, precision=115).dirichlet_beta())
        self.assertEqual(self.quartic.l(0, 100), Complex(Rational(3, 5), Rational(1, 5), 100))
        self.assertEqual(self.quartic.l(Float(0, 153), 70).precision, 70)
        self.assertEqual(self.quartic.l_derivative(Float(1, 89)).precision, 89)
        for m in RoundingMode:
            s = Float(2, 117)
            self.assertEqual(self.beta.l(s, rounding=m), s.dirichlet_beta(rounding=m))
        self.assertEqual(DirichletCharacter.principal(1).l(2j), Complex(2j).riemann_zeta())

    def test_ownership(self):
        self.assertIs(copy.deepcopy(self.beta), self.beta)
        self.assertEqual(pickle.loads(pickle.dumps(self.quartic)), self.quartic)
        self.assertEqual(pickle.loads(pickle.dumps(DirichletCharacter.principal(1))).order, 1)
        with self.assertRaises(AttributeError):
            self.quartic.modulus = 2

    def test_errors(self):
        with self.assertRaises(TypeError):
            DirichletCharacter()
        for table in ([], [None], [None, 0, 1, 3], [None, 0, 1, 3, 2, 0],
                      [None, 0, 1, 3, 4], [None, 0, 1, 2, 3],
                      [ctypes.c_size_t(-1).value, 0, 1, 3, 2]):
            with self.assertRaises(ValueError):
                DirichletCharacter.from_exponents(5, 4, table)
        with self.assertRaises(OverflowError):
            DirichletCharacter.principal(-1)
        with self.assertRaises(OverflowError):
            DirichletCharacter.quadratic(-(1 << 63) - 1)
        with self.assertRaises(ValueError):
            self.quartic.l_at_nonpositive(0)
        with self.assertRaises(ValueError):
            self.quartic.real_value(0)
        with self.assertRaises(TypeError):
            self.quartic.l("1")
        with self.assertRaises(ValueError):
            self.beta.induce(8).root_number()
        with self.assertRaises(ValueError):
            self.beta.jacobi_sum(self.quartic)
        with self.assertRaises(TypeError):
            self.beta.jacobi_sum(3)
        with self.assertRaises(TypeError):
            self.beta.value(3, rounding=0)
        with self.assertRaises(ValueError):
            DirichletCharacter.principal(7).l(1)
        with patch.object(DirichletCharacter._api, "principal", None):
            with self.assertRaises(NotImplementedError):
                DirichletCharacter.principal(5)
