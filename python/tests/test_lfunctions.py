"""Exact coefficient and certified L-function examples."""

import copy
import ctypes
import pickle
import unittest
from unittest.mock import patch

from puremp import (Complex, DirichletCharacter, DirichletSeries, EulerFactor,
                    EulerProductPlan, Float, Int, Matrix, Rational, RoundingMode)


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

    def test_prefix_sums(self):
        self.assertEqual(self.beta.summatory(0), 0)
        self.assertEqual(self.quartic.summatory_coefficients(0), (0,) * 4)
        block = 1 << 4111
        end = Int(block * 5 + 2)
        self.assertEqual(self.quartic.summatory_coefficients(end),
                         (block + 1, block + 1, block, block))
        units = DirichletCharacter.principal(12)
        self.assertEqual(units.summatory(block * 12 + 10), block * 4 + 3)
        for m in RoundingMode:
            self.assertEqual(self.quartic.complex_summatory(end, 71, m), 1 + 1j)
            x = units.complex_summatory(block * 12 + 10, 71, m)
            self.assertEqual(x.precision, 71)
            self.assertEqual(x, Float(block * 4 + 3, 71, m))
        for f in (self.beta.summatory, self.beta.summatory_coefficients, self.beta.complex_summatory):
            with self.assertRaises(ValueError):
                f(-1)
        with self.assertRaises(ValueError):
            self.quartic.summatory(1)

    def test_weighted_sums(self):
        self.assertEqual(self.beta.power_sum(12, 2), -72)
        values = self.quartic.power_sum_coefficients(Int(12), 2)
        self.assertEqual(values, (158, 197, 97, 73))
        self.assertTrue(all(isinstance(x, Int) for x in values))
        n = 10**100
        self.assertEqual(self.beta.power_sum(n, 2), -(n*n // 2))
        self.assertEqual(self.beta.power_sum(n, 0), self.beta.summatory(n))
        self.assertEqual(self.quartic.power_sum_coefficients(n+2, 0),
                         self.quartic.summatory_coefficients(n+2))
        with self.assertRaises(ValueError):
            self.quartic.power_sum(12, 2)
        for f in (self.beta.power_sum, self.quartic.power_sum_coefficients):
            for end, k in ((-1, 1), (2, 513)):
                with self.assertRaises(ValueError):
                    f(end, k)
            for k in (-1, 1 << 64):
                with self.assertRaises(OverflowError):
                    f(1, k)
            with self.assertRaises(TypeError):
                f(1, 1.5)
            with patch.object(DirichletCharacter._api, f.__name__, None):
                with self.assertRaises(NotImplementedError):
                    f(1, 0)

    def test_logarithmic_derivatives(self):
        zeta = DirichletCharacter.principal(1)
        self.assertEqual(Float(2).zeta_log_derivative(), -0.5699609930945329)
        self.assertEqual(self.beta.l_log_derivative(1), 0.24560958477731418)
        self.assertEqual(self.beta.l_log_derivative(1+1j),
                         0.12428655664552543 - 0.19990546896242087j)
        self.assertIsInstance(self.quartic.l_log_derivative(1), Complex)
        self.assertEqual(self.quartic.l_log_derivative(Float(1, 107)).precision, 107)
        for m in RoundingMode:
            for s in (Float(-1, 109), Complex(1, 1, precision=109)):
                self.assertEqual(zeta.l_log_derivative(s, rounding=m),
                                 s.zeta_log_derivative(rounding=m))
            v = self.quartic.l_log_derivative(1, 83, m)
            self.assertEqual(v.real, Float("0.157864535448183506549084854444665610278086", 83, m))
            self.assertEqual(v.imag, Float("-0.0883361325666501676595593328317427171537988", 83, m))
        for s in (Float(1), Complex(-2, 0)):
            with self.assertRaises(ValueError):
                s.zeta_log_derivative()
            with self.assertRaises(ValueError):
                zeta.l_log_derivative(s)
        with self.assertRaises(ValueError):
            DirichletCharacter.principal(30).l_log_derivative(0)
        with self.assertRaises(ValueError):
            self.beta.l_log_derivative(-1)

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


class Factors(unittest.TestCase):
    def test_duals_and_real_weil_polynomial(self):
        tau = EulerFactor.ramanujan(2)
        q = tau.determinant()
        self.assertEqual(q, 2048)
        self.assertTrue(tau.is_pure(q))
        self.assertFalse(tau.is_pure(q - 1))
        self.assertEqual(tau.real_weil_polynomial(q), (24, 1))
        self.assertEqual(EulerFactor.from_real_weil_polynomial((24, 1), q), tau)
        adjoint = tau.scaled_adjoint(q)
        self.assertEqual(adjoint, tau.symmetric_power(2))
        scalar = tau.tensor(tau.scaled_dual(q)).exact_quotient(adjoint)
        self.assertEqual(scalar.polynomial(), (1, -2048))
        self.assertEqual(scalar.scale_parameters_rational("1/2048"), EulerFactor([1, -1]))
        x = EulerFactor.from_parameters([2, 6])
        self.assertEqual(x.scaled_adjoint(3), EulerFactor.from_parameters([1, 3, 9]))
        with self.assertRaises(ValueError):
            x.scaled_dual(3)
        with self.assertRaises(ValueError):
            x.is_pure(0)
        with self.assertRaises(ValueError):
            tau.exact_quotient(x)
        with self.assertRaises(ValueError):
            x.real_weil_polynomial(9)
        with self.assertRaises(ValueError):
            EulerFactor.from_real_weil_polynomial((1, 2), 3)
        with self.assertRaises(TypeError):
            tau.exact_quotient([1])
        with patch.object(EulerFactor._api, "is_pure", None):
            with self.assertRaises(NotImplementedError):
                x.is_pure(1)

    def test_isolated(self):
        f = EulerFactor([1, -2, 1])
        for j in [0, 1, 17, 2**45 + 3, 2**64 - 1]:
            self.assertEqual(f.coefficient(j), j + 1)
            self.assertIsInstance(f.coefficient(j), Int)
            self.assertEqual(f.power_sum(j), 2)
        g = EulerFactor([1, -1, -1])
        for method in (g.coefficient, g.power_sum):
            with self.assertRaises(ValueError):
                method(2**64 - 1)
            for j in [-1, 2**64]:
                with self.assertRaises(OverflowError):
                    method(j)
            with self.assertRaises(TypeError):
                method(0.5)
            with patch.object(EulerFactor._api, method.__name__, None):
                with self.assertRaises(NotImplementedError):
                    method(1)

    def test_schur(self):
        f = EulerFactor([1, -2, 3, -5])
        hook = f.schur_functor(iter([2, 1, 0]))
        self.assertEqual(hook.degree, 8)
        self.assertEqual(f.schur_trace([2, 1]), 1)
        self.assertIsInstance(f.schur_trace([2, 1]), Int)
        self.assertEqual(f.tensor(f.symmetric_power(2)), f.symmetric_power(3).direct_sum(hook))
        self.assertEqual(f.schur_functor([]), EulerFactor([1, -1]))
        self.assertEqual(f.schur_trace(()), 1)
        self.assertEqual(f.schur_functor([1] * 4), EulerFactor([1]))
        self.assertEqual(f.schur_trace([1] * 4), 0)
        self.assertEqual(f.schur_functor([1, 1]), f.exterior_power(2))
        self.assertEqual(f.schur_functor([2]), f.symmetric_power(2))
        wide = EulerFactor.from_parameters([1] * 32)
        self.assertEqual(wide.schur_trace((2, 1)), 10912)
        with self.assertRaises(ValueError):
            wide.schur_functor((2, 1))

    def test_schur_validation(self):
        f = EulerFactor([1, -5, 6])
        for method in (f.schur_functor, f.schur_trace):
            for invalid in ([1, 2], [2, 0, 1]):
                with self.assertRaises(ValueError):
                    method(invalid)
            for invalid in ([-1], [2**64]):
                with self.assertRaises(OverflowError):
                    method(invalid)
            with self.assertRaises(TypeError):
                method([1.5])
            with patch.object(EulerFactor._api, method.__name__, None):
                with self.assertRaises(NotImplementedError):
                    method([1])

    def test_parameters(self):
        f = EulerFactor([1, -5, 6])
        self.assertEqual(f.degree, 2)
        self.assertEqual(f, EulerFactor.from_parameters([2, 3]))
        self.assertEqual(f, EulerFactor.from_matrix([[2, -17], [0, 3]]))
        self.assertEqual(f.polynomial(), (1, -5, 6))
        self.assertEqual(f.coefficients(4), (1, 5, 19, 65, 211))
        self.assertEqual(f.power_sums(3), (2, 5, 13, 35))
        self.assertEqual(f.symmetric_power(2), EulerFactor.from_parameters([4, 6, 9]))
        self.assertEqual(f.exterior_power(2), EulerFactor([1, -6]))
        self.assertEqual(f.tensor(f), f.symmetric_power(2).direct_sum(f.exterior_power(2)))
        self.assertEqual(pickle.loads(pickle.dumps(f)), f)

    def test_transforms(self):
        f = EulerFactor.from_power_sums((2, 3, -1))
        self.assertEqual(f, EulerFactor([1, -3, 5]))
        self.assertEqual(f.base_change(2), EulerFactor([1, 1, 25]))
        self.assertEqual(f.base_change(2).substitute_power(2), EulerFactor([1, 0, 1, 0, 25]))
        self.assertEqual(f.scale_parameters(-3), EulerFactor([1, 9, 45]))
        self.assertEqual(f.scale_parameters(0), EulerFactor([1]))
        self.assertEqual(f.scale_parameters(1 << 128),
                         EulerFactor([1, -3 << 128, 5 << 256]))
        for row in ([1, 0], [2, 1, 0], [1, 2, 3]):
            with self.assertRaises(ValueError):
                EulerFactor.from_power_sums(row)
        with self.assertRaises(ValueError):
            f.base_change(0)
        with self.assertRaises(OverflowError):
            f.substitute_power(-1)

    def test_twist(self):
        f = EulerFactor.ramanujan(3)
        self.assertEqual(f, EulerFactor.hecke(12, 3, 252))
        self.assertEqual(f.coefficients(2), (1, 252, Int.ramanujan_tau(9)))
        chi = DirichletCharacter.quadratic(-4)
        self.assertEqual(f.twist(chi, 3).polynomial(), (1, 252, 3**11))
        self.assertEqual(chi.euler_factor(2), EulerFactor([1]))
        self.assertEqual(chi.euler_factor(3), EulerFactor([1, 1]))

    def test_errors(self):
        with self.assertRaises(ValueError):
            EulerFactor([0])
        with self.assertRaises(ValueError):
            EulerFactor.from_matrix([[1, 2]])
        with self.assertRaises(ValueError):
            EulerFactor.ramanujan(6)
        with self.assertRaises(OverflowError):
            EulerFactor([1]).coefficients(-1)
        with self.assertRaises(TypeError):
            EulerFactor([1]).tensor([1])


class Series(unittest.TestCase):
    def test_prefix(self):
        for entries in [(), (1,), (-1, 2, -3, 4), (1 << 891, -(1 << 130), 14)]:
            a = DirichletSeries(iter(entries))
            self.assertEqual(a.coefficients(), entries)
            self.assertEqual(len(a), len(entries))
            self.assertEqual(a.coefficient_matrix(), Matrix([entries]))
            self.assertEqual(pickle.loads(pickle.dumps(a)), a)
            self.assertEqual(a.partial_sums(), tuple(sum(entries[:j + 1]) for j in range(len(a))))
            for n, x in enumerate(entries, 1):
                self.assertIsInstance(a[n], Int)
                self.assertEqual(a[n], x)
                self.assertEqual(a.summatory(n), sum(entries[:n]))
            for n in (0, -1, 2**127, len(entries) + 1):
                with self.assertRaises(IndexError):
                    a[n]

    def test_convolution(self):
        a = DirichletSeries.zeta(48)
        self.assertTrue(a.is_multiplicative)
        self.assertEqual(a * a, DirichletSeries.divisor_sigma(0, 48))
        self.assertEqual(a.inverse() * a, DirichletSeries.unit(48))
        self.assertEqual(a**-3, a.inverse()**3)
        self.assertEqual(a.truncate(4).coefficients(), (1, 1, 1, 1))
        chi = DirichletCharacter.quadratic(-4)
        self.assertEqual(a.twist(chi), DirichletSeries.from_character(chi, 48))
        self.assertEqual((a * a.twist(chi)).truncate(10).coefficients(),
                         (1, 1, 0, 1, 2, 0, 0, 1, 1, 2))
        quartic = DirichletCharacter.from_exponents(5, 4, [None, 0, 1, 3, 2])
        self.assertEqual(a.twisted_summatory(quartic, 7), (2, 2, 1, 1))

    def test_exact_convolution_roots(self):
        zeta = DirichletSeries.zeta(128)
        square = DirichletSeries.divisor_sigma(0, 128)
        self.assertEqual(square.root(2), zeta)
        self.assertEqual(square.pow_ratio(-3, 2), zeta**-3)
        self.assertEqual(zeta.pow_ratio(-(1 << 63), 1 << 63), zeta.inverse())
        self.assertEqual(zeta.pow_ratio(0, (1 << 64) - 1), DirichletSeries.unit(128))
        maximum = (1 << 64) - 1
        self.assertEqual(DirichletSeries([1, maximum]).root(maximum), DirichletSeries.zeta(2))
        a = DirichletSeries([1, 2, 0, 0])
        self.assertEqual(a.truncate(3).root(2).coefficients(), (1, 1, 0))
        for invalid in (a, zeta, DirichletSeries([]), DirichletSeries([-1])):
            with self.assertRaises(ValueError):
                invalid.root(2)
            with self.assertRaises(ValueError):
                invalid.pow_ratio(3, 2)
        with self.assertRaises(ValueError):
            zeta.root(0)
        with self.assertRaises(ValueError):
            zeta.pow_ratio(1, 0)
        with self.assertRaises(TypeError):
            zeta.root(1.5)
        for bad in (-1, 1 << 64):
            with self.assertRaises(OverflowError):
                zeta.root(bad)
            with self.assertRaises(OverflowError):
                zeta.pow_ratio(1, bad)
        with self.assertRaises(OverflowError):
            zeta.pow_ratio(1 << 63, 3)
        for method, args in ((square.root, (2,)), (square.pow_ratio, (-1, 2))):
            with patch.object(DirichletSeries._api, method.__name__, None):
                with self.assertRaises(NotImplementedError):
                    method(*args)

    def test_products(self):
        chi = DirichletCharacter.quadratic(-4)
        factors = [(p, chi.euler_factor(p)) for p in (2, 3, 5, 7)]
        plan = EulerProductPlan(10)
        self.assertEqual(plan.through, 10)
        self.assertEqual(plan.expand(iter(factors)), DirichletSeries.from_character(chi, 10))
        self.assertEqual(DirichletSeries.from_euler_product(10, factors), plan.expand(factors))
        tau = DirichletSeries.ramanujan_tau(10)
        self.assertEqual(tau.euler_factor(3), EulerFactor.ramanujan(3))
        table = tau.to_euler_product()
        self.assertEqual(table.shape, (4, 4))
        self.assertEqual(pickle.loads(pickle.dumps(plan)).expand(table), tau)
        self.assertEqual(DirichletSeries.from_euler_product(10, table), tau)
        self.assertEqual(DirichletSeries.from_euler_product(1, []), DirichletSeries.unit(1))
        self.assertEqual(EulerProductPlan(0).expand([]), DirichletSeries([]))

    def test_mixed_degrees(self):
        # Include fresh short-lived handles and pass the same factor twice.
        def factors():
            yield 2, EulerFactor([1, 0, 2] + [0] * 60 + [1])
            one = EulerFactor([1, -1])
            yield 3, one
            yield 5, one
            yield 7, EulerFactor([1])

        plan = EulerProductPlan(10)
        expected = DirichletSeries([1, 0, 1, -2, 1, 0, 0, 0, 1, 0])
        with patch.object(EulerFactor, "polynomial", side_effect=AssertionError):
            self.assertEqual(plan.expand(factors()), expected)
            self.assertEqual(DirichletSeries.from_euler_product(10, factors()), expected)
        # The earlier matrix-only ABI gives the same answer.
        with patch.object(EulerProductPlan._api, "expand_factors", None), \
                patch.object(DirichletSeries._api, "from_factors", None):
            self.assertEqual(plan.expand(factors()), expected)
            self.assertEqual(DirichletSeries.from_euler_product(10, factors()), expected)
        with self.assertRaises(OverflowError):
            plan.expand([(-1, EulerFactor([1]))])
        with self.assertRaises(ValueError):
            plan.expand([(2, EulerFactor([1]))] * 7)

    def test_errors(self):
        with self.assertRaises(ValueError):
            DirichletSeries([Rational(2, 3)])
        with self.assertRaises(ValueError):
            DirichletSeries([2]).inverse()
        with self.assertRaises(ValueError):
            DirichletSeries([1]) * DirichletSeries.zeta(3)
        with self.assertRaises(ValueError):
            DirichletSeries([1, 1, 1, 1, 1, 12]).to_euler_product()
        for factors in ([], [(2, EulerFactor([1]))], [(3, EulerFactor([1])), (2, EulerFactor([1]))]):
            with self.assertRaises(ValueError):
                EulerProductPlan(4).expand(factors)
        with self.assertRaises(OverflowError):
            DirichletSeries.divisor_sigma(1 << 32, 2)
        with self.assertRaises(OverflowError):
            DirichletSeries.zeta(2) ** -(1 << 64)
        with self.assertRaises(TypeError):
            DirichletSeries.from_character(42, 3)
        with self.assertRaises(TypeError):
            DirichletSeries.from_euler_product(2, [(2, 1)])
