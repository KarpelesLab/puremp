"""Character Eisenstein series and their independently owned exact data."""

import pickle
import unittest

from puremp import (
    DirichletCharacter, DirichletSeries, EisensteinSeries, EulerFactor, QExpansion, Rational,
)


class CharacterEisensteinSeries(unittest.TestCase):
    def test_theta_square(self):
        one = DirichletCharacter.principal(1)
        beta = DirichletCharacter.quadratic(-4)
        f = EisensteinSeries(1, one, beta)
        g = EisensteinSeries(1, beta, one)
        self.assertEqual((f.weight, f.level, f.is_quasimodular), (1, 4, False))
        self.assertEqual(f.first_character, one)
        self.assertEqual(f.second_character, beta)
        self.assertEqual(pickle.loads(pickle.dumps(f)), f)
        del one, beta
        self.assertEqual(f.constant_term(), Rational(1, 4))
        self.assertEqual(g.coefficient(0), f.constant_term())
        self.assertEqual(f.coefficient(65537), 2)
        q = f.q_expansion(128)
        a = f.coefficients(128)
        local = f.euler_factor(3)
        del f
        self.assertIsInstance(q, QExpansion)
        self.assertIsInstance(a, DirichletSeries)
        self.assertIsInstance(local, EulerFactor)
        self.assertEqual(q, g.q_expansion(128))
        self.assertEqual(q.scale(4), QExpansion.theta_series(2, 128))
        self.assertEqual(a, q.to_dirichlet_series())
        self.assertEqual(local.polynomial(), (1, 0, -1))

    def test_weight_two_and_order_of_characters(self):
        one = DirichletCharacter.principal(1)
        chi = DirichletCharacter.quadratic(5)
        e2 = EisensteinSeries(2, one, one)
        self.assertTrue(e2.is_quasimodular)
        self.assertEqual(e2.q_expansion(40).scale(-24), QExpansion.eisenstein(2, 40))
        f = EisensteinSeries(2, one, chi)
        g = EisensteinSeries(2, chi, one)
        self.assertFalse(f.is_quasimodular)
        self.assertEqual(f.constant_term(), Rational(-1, 5))
        self.assertEqual(g.constant_term(), 0)
        self.assertEqual(f.coefficient(2), -1)
        self.assertEqual(g.coefficient(2), 1)
        self.assertEqual(f.euler_factor(5).polynomial(), (1, -1))
        self.assertEqual(g.euler_factor(5).polynomial(), (1, -5))

    def test_bounds_and_validation(self):
        one = DirichletCharacter.principal(1)
        for weight, second in [(0, one), (514, one), (1, one), (2, DirichletCharacter.principal(2))]:
            with self.assertRaises(ValueError):
                EisensteinSeries(weight, one, second)
        with self.assertRaises(TypeError):
            EisensteinSeries(2, one, 1)
        f = EisensteinSeries(2, one, one)
        with self.assertRaises(OverflowError):
            f.coefficient(-1)
        with self.assertRaises(ValueError):
            f.euler_factor(4)
        with self.assertRaises(ValueError):
            f.q_expansion(65537)
        with self.assertRaises(ValueError):
            f.coefficients(2**20 + 1)
        f = EisensteinSeries(512, one, DirichletCharacter.quadratic(257))
        with self.assertRaises(ValueError):
            f.constant_term()
        self.assertEqual(f.coefficients(1)[1], 1)
