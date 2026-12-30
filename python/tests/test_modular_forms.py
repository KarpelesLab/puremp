"""Exact q expansions and level-one critical L-values."""

import pickle
import unittest

from puremp import (
    DirichletCharacter, DirichletSeries, Float, LevelOneCuspForm, ManinRelations, ModularFormBasis,
    HeckePeriodRelations, QExpansion, Rational, RoundingMode,
)


class Expansions(unittest.TestCase):
    def test_laurent(self):
        j = QExpansion.j_invariant(4)
        self.assertEqual((j.first_exponent, j.through, len(j)), (-1, 4, 6))
        self.assertEqual(j[-1], 1)
        self.assertEqual(j[0], 744)
        self.assertEqual(j[1], 196884)
        self.assertEqual(j[4], 20245856256)
        self.assertEqual(tuple(j), j.coefficients())
        self.assertEqual(j.truncate(0), QExpansion([1, 744], first=-1))
        self.assertEqual(pickle.loads(pickle.dumps(j)), j)
        self.assertEqual(j.theta()[-1], -1)
        self.assertEqual((j * j).through, 3)
        self.assertEqual((j + j) - j, j)
        self.assertEqual(j * -1, -j)
        for n in (-2, 5, -2**60, 2**60):
            with self.assertRaises(IndexError):
                j[n]

    def test_forms(self):
        e4 = QExpansion.eisenstein(4, 20)
        e6 = QExpansion.eisenstein(6, 20)
        delta = QExpansion.discriminant(20)
        self.assertEqual(e4 * e4 * e4 - e6 * e6, 1728 * delta)
        self.assertEqual(e4.serre_derivative(4), Rational(-1, 3) * e6)
        self.assertEqual(delta.serre_derivative(12), delta.scale(0))
        self.assertEqual(delta.hecke(12, 2), -24 * delta.truncate(10))
        self.assertEqual(delta.v_operator(3).u_operator(3), delta)
        self.assertEqual(delta.to_dirichlet_series(), DirichletSeries.ramanujan_tau(20))
        chi = DirichletCharacter.quadratic(-4)
        self.assertEqual(delta.twist(chi).to_dirichlet_series(), delta.to_dirichlet_series().twist(chi))
        self.assertEqual(QExpansion.eisenstein(12, 20)[1], Rational(65520, 691))

    def test_products(self):
        self.assertEqual(QExpansion.eta_quotient([(1, 24)], 30), QExpansion.discriminant(30))
        partitions = QExpansion.partitions(50)
        self.assertEqual(QExpansion.q_product([(1, -1)], 50), partitions)
        self.assertEqual(partitions[50], 204226)
        self.assertEqual(QExpansion.theta_series(4, 10)[5], 48)
        self.assertEqual(QExpansion.q_product([], 3), QExpansion([1, 0, 0, 0]))

    def test_errors(self):
        with self.assertRaises(ValueError):
            QExpansion([])
        with self.assertRaises(OverflowError):
            QExpansion([1], first=2**31)
        with self.assertRaises(OverflowError):
            QExpansion.discriminant(-1)
        with self.assertRaises(OverflowError):
            QExpansion.eisenstein(2**32, 3)
        with self.assertRaises(ValueError):
            QExpansion.eisenstein(3, 5)
        with self.assertRaises(ValueError):
            QExpansion.eisenstein(12, 5).to_dirichlet_series()
        with self.assertRaises(ValueError):
            QExpansion.eta_quotient([(1, 1)], 6)
        with self.assertRaises(TypeError):
            QExpansion([1]).twist(1)


class ModularForms(unittest.TestCase):
    def test_basis(self):
        basis = ModularFormBasis(12, 24)
        self.assertEqual((basis.weight, basis.through, basis.dimension, len(basis)), (12, 24, 2, 2))
        self.assertEqual(basis[1], QExpansion.discriminant(24))
        self.assertEqual(basis[-1], basis.form(1))
        self.assertEqual(list(basis), [basis[0], basis[1]])
        self.assertEqual(basis.hecke_matrix(2)[1, 1], -24)
        e12 = QExpansion.eisenstein(12, 24)
        coordinates = basis.decompose(e12)
        self.assertEqual(coordinates, (1, Rational(-432000, 691)))
        self.assertEqual(basis.compose(coordinates), e12)
        self.assertEqual(pickle.loads(pickle.dumps(basis))[1], basis[1])

    def test_critical_values(self):
        delta = LevelOneCuspForm.discriminant()
        self.assertEqual((delta.weight, delta.root_number), (12, 1))
        self.assertEqual(delta.l(6), 0.7921228386460306)
        self.assertIsInstance(delta.l(6), Float)
        recovered = LevelOneCuspForm(12, QExpansion([0, 1]))
        self.assertEqual(recovered.q_expansion(24), delta.q_expansion(24))
        self.assertEqual(pickle.loads(pickle.dumps(delta)).l(6, 100), recovered.l(6, 100))
        for mode in RoundingMode:
            values = delta.critical_values(96, mode)
            completed = delta.completed_critical_values(96, mode)
            self.assertEqual(len(values), 11)
            self.assertEqual(completed, completed[::-1])
            self.assertEqual(values[5], recovered.l(6, 96, mode))
            self.assertEqual(completed[8], delta.completed_l(9, 96, mode))
            self.assertTrue(all(x.precision == 96 for x in values + completed))

    def test_odd_sign(self):
        basis = ModularFormBasis(18, 12)
        f = basis.cusp_form(QExpansion.eisenstein(6, 12) * QExpansion.discriminant(12))
        self.assertEqual(f.root_number, -1)
        self.assertEqual(f.l(9, 112), 0)
        a = f.completed_critical_values(112)
        self.assertEqual(a, tuple(-x for x in reversed(a)))
        self.assertEqual(f.q_expansion(18), QExpansion.eisenstein(6, 18) * QExpansion.discriminant(18))

    def test_errors(self):
        basis = ModularFormBasis(12, 12)
        with self.assertRaises(IndexError):
            basis[2]
        with self.assertRaises(ValueError):
            basis.cusp_form(basis[0])
        with self.assertRaises(ValueError):
            basis.compose([1])
        with self.assertRaises(ValueError):
            basis.decompose(QExpansion([1, 0, 1]))
        with self.assertRaises(ValueError):
            LevelOneCuspForm.discriminant().l(12)
        with self.assertRaises(ValueError):
            LevelOneCuspForm.discriminant().completed_critical_values(4097)
        with self.assertRaises(TypeError):
            LevelOneCuspForm.discriminant().critical_values(rounding=3)


class Periods(unittest.TestCase):
    def test_manin(self):
        system = ManinRelations(12)
        self.assertEqual(pickle.loads(pickle.dumps(system)).weight, 12)
        self.assertEqual(system.odd_kernel().shape, (2, 6))
        self.assertEqual(system.even_kernel().shape, (1, 5))
        for a, kernel in [(system.odd(), system.odd_kernel()),
                          (system.even(), system.even_kernel())]:
            self.assertTrue(all(x == 0 for row in a @ kernel.T for x in row))
        self.assertEqual(ManinRelations(2).odd_kernel().shape, (0, 1))
        self.assertEqual(ManinRelations(2).even_kernel().shape, (0, 0))

    def test_exact_periods(self):
        periods = LevelOneCuspForm.discriminant().critical_periods()
        self.assertEqual((periods.weight, periods.t2_eigenvalue), (12, -24))
        self.assertEqual(periods.ratios(), tuple(periods.ratio(k) for k in range(1, 12)))
        self.assertEqual(periods.ratio(3), Rational(691, 1620))
        self.assertEqual(periods.quotient(4, 6), Rational(5, 4))
        self.assertEqual(periods.scaled_l_quotient(4, 6), 25)
        self.assertEqual(periods.odd_polynomial()[3], Rational(-125, 2))
        self.assertEqual(periods.even_polynomial()[2], Rational(691, 36))
        self.assertEqual(pickle.loads(pickle.dumps(periods)).ratios(), periods.ratios())
        with self.assertRaises(ValueError):
            periods.quotient(1, 2)
        with self.assertRaises(ValueError):
            periods.ratio(0)
        with self.assertRaises(ValueError):
            LevelOneCuspForm(12, QExpansion([0, 0])).critical_periods()
        with self.assertRaises(ValueError):
            ManinRelations(129)


class HeckePeriods(unittest.TestCase):
    def test_arbitrary_forms(self):
        relations = HeckePeriodRelations(24)
        self.assertEqual((relations.weight, relations.dimension), (24, 2))
        self.assertEqual(relations.matrix().shape, (23, 2))
        self.assertEqual(relations.t2_matrix().shape, (2, 2))
        self.assertEqual(relations.coefficients(12),
                         (Rational(371437, 2511648000), Rational(847, 60279552000)))
        self.assertEqual(relations.coefficients(12), relations.matrix()[11])
        self.assertEqual(pickle.loads(pickle.dumps(relations)).coefficients(12),
                         relations.coefficients(12))
        basis = ModularFormBasis(24, 2)
        f = basis.cusp_form(basis[2])
        for s in (1, 3, 4, 7, 12, 23):
            g = relations.reference_form(f, s)
            self.assertEqual(g.completed_l(1 if s % 2 else 2, 98), f.completed_l(s, 98))

    def test_special_spaces(self):
        self.assertEqual(HeckePeriodRelations(12).coefficients(3), (Rational(691, 1620),))
        empty = HeckePeriodRelations(4)
        self.assertEqual(empty.matrix().shape, (3, 0))
        self.assertEqual(empty.coefficients(1), ())
        with self.assertRaises(ValueError):
            HeckePeriodRelations(13)
        with self.assertRaises(ValueError):
            empty.coefficients(4)
        with self.assertRaises(TypeError):
            empty.reference_form(1, 2)
        with self.assertRaises(ValueError):
            empty.reference_form(LevelOneCuspForm.discriminant(), 2)


class CuspOperators(unittest.TestCase):
    def test_rankin_cohen(self):
        e4 = QExpansion.eisenstein(4, 10)
        e6 = QExpansion.eisenstein(6, 10)
        delta = QExpansion.discriminant(10)
        self.assertEqual(e4.rankin_cohen(e6, 4, 6, 1), -3456 * delta)
        self.assertEqual(e4.rankin_cohen(e4, 4, 4, 2), 4800 * delta)
        with self.assertRaises(TypeError):
            e4.rankin_cohen(1, 4, 6, 1)
        with self.assertRaises(ValueError):
            e4.rankin_cohen(e6, 4, 6, 513)

    def test_cusp_operators(self):
        delta = LevelOneCuspForm.discriminant()
        b = ModularFormBasis(12, 1)
        self.assertEqual(b.cusp_dimension, 1)
        for m in [1, 2, 3, 6, 17]:
            a = b.cusp_hecke_trace(m)
            self.assertEqual(b.cusp_hecke_matrix(m)[0, 0], a)
            self.assertEqual(b.cusp_hecke_polynomial(m), (-a, 1))
            self.assertEqual(delta.hecke(m).q_expansion(6), delta.q_expansion(6) * a)
        self.assertEqual(b.cusp_euler_factor(2).polynomial(), (1, 24, 2048))
        b = ModularFormBasis(24, 2)
        self.assertEqual(b.cusp_dimension, 2)
        self.assertEqual(b.cusp_hecke_polynomial(2), (-20468736, -1080, 1))
        self.assertEqual(b.cusp_euler_factor(2).degree, 4)
        self.assertEqual(b.cusp_euler_factor(2).power_sums(1)[1], b.cusp_hecke_trace(2))
        with self.assertRaises(ValueError):
            b.cusp_euler_factor(4)
        with self.assertRaises(ValueError):
            delta.hecke(0)
