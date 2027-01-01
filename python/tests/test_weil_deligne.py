"""Local factors with monodromy and abelian inertia."""
import unittest

from puremp import DirichletCharacter as C, EulerFactor as E, QuadraticZeta, WeilDeligne as W


class LocalTests(unittest.TestCase):
    def test_strings(self):
        a = W.multiplicative(5, False)
        self.assertEqual(a, W(5, E([1, 1]), 2))
        self.assertEqual(a.blocks[0].length, 2)
        self.assertEqual(a.blocks[0].kernel, E([1, 1]))
        self.assertEqual((a.dimension, a.inertia_invariants_dimension), (2, 2))
        self.assertEqual((a.monodromy_rank, a.kernel_dimension), (1, 1))
        self.assertEqual(a.frobenius_factor(), E([1, 6, 5]))
        self.assertEqual(a.kernel_factor(), a.euler_factor())
        v = a.base_change(2)
        self.assertEqual((v.prime, v.residue_degree, v.residue_cardinality), (5, 2, 25))
        self.assertEqual(v.kernel_factor(), E([1, -1]))
        self.assertEqual(v.determinant().euler_factor(), E([1, -25]))

    def test_inertia(self):
        c = C.quadratic(8)
        t = c.weil_deligne(2)
        x = W(2, E([1, -1]), 2, c)
        self.assertEqual(x, W.multiplicative(2).twist(c))
        self.assertEqual(x.local_degree, 0)
        self.assertEqual(x.conductor_exponent, 6)
        self.assertEqual(x.swan_conductor, 4)
        self.assertEqual(x.blocks[0].inertia_exponent, 3)
        self.assertEqual(x.blocks[0].inertia, c)
        self.assertEqual(x.euler_factor(), E([1]))
        self.assertEqual(x.tensor_euler_factor(t), E([1, -1]))
        self.assertEqual(x.tensor_conductor_exponent(t), 1)
        self.assertEqual(x.tensor(t), W.multiplicative(2))
        self.assertEqual(QuadraticZeta(8).weil_deligne(2), W(2, E([1, -1])).direct_sum(t))
        self.assertEqual(x.exterior_power(2), x.determinant())
        self.assertEqual(x.symmetric_power(2).local_degree, 1)

    def test_powers_and_duals(self):
        quartic = C.from_exponents(5, 4, [None, 0, 1, 3, 2])
        v = W(5, E([1, -1]), 2, quartic)
        self.assertEqual(v.scaled_dual(5).blocks[0].inertia, quartic.conjugate())
        self.assertEqual(v.scaled_tensor_dual(v, 5), v.tensor(v.scaled_dual(5)))
        self.assertEqual(v.scaled_adjoint(5), W(5, E([1, -1]), 3))
        self.assertEqual(v.symmetric_power(4).euler_factor(), E([1, -1]))
        self.assertEqual(v.exterior_power(3).blocks, ())
        a = E.from_parameters([3, 6])
        b = E.from_parameters([3, -6])
        self.assertEqual(a.scaled_tensor_dual(b, 2), E.from_parameters([2, -1, 4, -2]))
        with self.assertRaises(ValueError):
            b.scaled_dual(2)

    def test_errors(self):
        v = W.multiplicative(3)
        for op in [lambda: W(6, E([1, 1])), lambda: W(3, E([1, 1]), 0),
                   lambda: W(3, E([1, 1]), 1, C.quadratic(8)),
                   lambda: v.tensor(W.multiplicative(5)),
                   lambda: v.tensor_conductor_exponent(v.base_change(2)),
                   lambda: v.symmetric_power(4096), lambda: v.scaled_dual(1)]:
            with self.assertRaises(ValueError):
                op()
        with self.assertRaises(TypeError):
            v.tensor(3)
        with self.assertRaises(TypeError):
            W.multiplicative(3, 2)
