"""Finite inertia, rational local factors and exact changes of basis."""
import pickle
import unittest

from puremp import (DirichletCharacter, EulerFactor, InertiaGroup as G, Matrix, QuadraticZeta,
                    MatrixWeilDeligne as W, Rational as Q, WeilDeligne)


def s3():
    table = [[(i + (j if i < 3 else -j)) % 3 + 3 * ((i // 3 + j // 3) % 2)
              for j in range(6)] for i in range(6)]
    return G(3, table, range(6), [0, 1, 1, 0, 0, 0])


class InertiaTests(unittest.TestCase):
    def test_large_cyclic(self):
        g = G.cyclic(3, 256, 171)
        self.assertEqual((g.order, g.generators, g.frobenius[1]), (256, (1,), 171))
        with self.assertRaises(ValueError):
            G.tame(3, 1025)

    def test_local_constructions(self):
        g = G.cyclotomic(2, 3)
        self.assertEqual(g.depths, (0, 1, 3, 1))
        self.assertEqual(g.regular().conductor_exponent, 8)
        self.assertEqual(g.augmentation().local_degree, 0)
        v = s3().permutation(iter([3, 0]))
        self.assertEqual((v.dimension, v.local_degree, v.conductor_exponent), (3, 1, 3))
        self.assertEqual(s3().augmentation([3, 0]).dimension, 2)
        w = W.special(3, 12)
        self.assertEqual((w.dimension, w.monodromy_rank, w.local_degree), (12, 11, 1))
        for invalid in ([], [1, 2], [0, 0], [0, 4, 5]):
            with self.assertRaises(ValueError):
                g.permutation(invalid)
        with self.assertRaises(ValueError):
            W.special(3, 0)

    def test_rational_character_orbits(self):
        chi = DirichletCharacter.from_exponents(5, 4, [None, 0, 1, 3, 2])
        self.assertEqual(chi.matrix_weil_deligne(2).euler_denominator(), (1, 0, 1))
        self.assertEqual(chi.matrix_weil_deligne(5).conductor_exponent, 2)
        self.assertEqual(QuadraticZeta(-4).matrix_weil_deligne(2).local_degree, 1)
        self.assertEqual(W.quadratic(2, -2).conductor_exponent, 3)
        self.assertEqual(W.quadratic(3, 5).euler_denominator(), (1, 1))
        with self.assertRaises(ValueError):
            chi.induce(25).matrix_weil_deligne(2)
        with self.assertRaises(ValueError):
            W.quadratic(5, 0)

    def test_larger_parameters(self):
        d = 51
        shift = [[int(i == (j + 1) % d) for j in range(d)] for i in range(d)]
        v = W.unramified(3, shift)
        self.assertEqual((v.dimension, v.local_degree), (d, d))
        self.assertEqual(v.euler_denominator(), (Q(1),) + (Q(0),) * (d - 1) + (Q(-1),))
        self.assertEqual(v.exterior_power(d - 1).dimension, d)
        st = W.unramified(3, [[1, 0], [0, 3]], [[0, 1], [0, 0]])
        w = st.symmetric_power(63)
        self.assertEqual((w.dimension, w.monodromy_rank, w.local_degree), (64, 63, 1))
        self.assertEqual(w.euler_denominator(), (Q(1), Q(-1)))

    def test_groups(self):
        g = pickle.loads(pickle.dumps(s3()))
        self.assertEqual((g.prime, g.order, g.generators), (3, 6, (1, 3)))
        self.assertEqual(g.depths, (0, 1, 1, 0, 0, 0))
        self.assertEqual(g.multiplication[3][1], 5)
        self.assertEqual([g.lower_order(i) for i in range(3)], [6, 3, 1])
        self.assertEqual(G.cyclic(2, 4, 1, [(2, 4), (6, 2)]).depths, (0, 2, 6, 2))
        self.assertEqual(G.tame(2, 3).frobenius, (0, 2, 1))
        with self.assertRaises(ValueError):
            G.tame(3, 3)
        with self.assertRaises(ValueError):
            G.cyclic(2, 3, 1)
        with self.assertRaises(ValueError):
            G(3, g.multiplication, g.frobenius, [0, 1])
        with self.assertRaises(ValueError):
            G(3, g.multiplication, g.frobenius, [0, 1, 0, 1, 0, 0])

    def test_breaks(self):
        g = s3()
        half = Q(1, 2)
        self.assertEqual(g.upper_index(1), half)
        self.assertEqual(g.lower_index(half), 1)
        self.assertEqual((g.upper_order(0), g.upper_order(half), g.upper_order(1)), (6, 3, 1))
        for fn in (g.upper_order, g.upper_index, g.lower_index):
            with self.assertRaises(ValueError):
                fn(-1)
        w = W(g, [[2, 0], [0, 2]], generators=([[0, -1], [1, -1]], [[1, -1], [0, -1]]))
        self.assertEqual(w.break_profile(), ((half, 2),))
        v = w.tensor(w).base_change(3)
        self.assertEqual(v.break_profile(), ((-1, 1), (0, 1), (half, 2)))
        pieces = v.break_decomposition()
        del v
        self.assertEqual(tuple(part.upper for part in pieces), (-1, 0, half))
        self.assertEqual(pieces[2].parameter.residue_degree, 3)
        self.assertEqual(pieces[2].parameter.swan_conductor, 1)
        for x in pieces:
            self.assertEqual(x.projector() @ x.basis, x.basis)
            for y in pieces:
                if x is not y:
                    self.assertEqual((x.coordinates @ y.basis).rank(), 0)
        z = w.exterior_power(3)
        self.assertEqual(z.break_profile(), ())
        self.assertEqual(z.break_decomposition(), ())

    def test_monodromy_quotients(self):
        v = W.unramified(3, [[1, 0], [0, 3]], [[0, 1], [0, 0]])
        parts = v.tensor(v).monodromy_primitives()
        del v
        self.assertEqual([(k, w.frobenius_denominator()) for k, w in parts],
                         [(1, (1, -3)), (3, (1, -1))])
        self.assertTrue(all(w.monodromy_rank == 0 for _, w in parts))

    def test_tensor(self):
        g = s3()
        r, s = Matrix([[0, -1], [1, -1]]), Matrix([[1, -1], [0, -1]])
        w = W(g, [[2, 0], [0, 2]], generators=(x for x in (r, s)))
        del g
        self.assertEqual(w.fixed_dimension(1), 0)
        self.assertEqual((w.conductor_exponent, w.swan_conductor), (3, 1))
        self.assertEqual(w.inertia(5), s @ r)
        self.assertEqual(w.tensor(w).euler_factor(), EulerFactor([1, -4]))
        self.assertEqual(w.dual().frobenius_denominator(), (1, -1, Q("1/4")))
        self.assertEqual(w.tensor(w.dual()).local_degree, 1)
        self.assertEqual(w.symmetric_power(2).euler_denominator(), (1, -4))
        self.assertEqual(w.exterior_power(2).local_degree, w.determinant().local_degree)
        sign = W(G.tame(3, 2), [[1]], generators=[[[-1]]])
        eps = sign.pullback(w.group, [0, 0, 0, 1, 1, 1])
        self.assertEqual(w.direct_sum(eps).conductor_exponent, 4)
        self.assertEqual(w.base_change(2).residue_degree, 2)
        with self.assertRaises(ValueError):
            w.tensor(sign)
        with self.assertRaises(ValueError):
            w.inertia(6)
        with self.assertRaises(ValueError):
            W(w.group, w.frobenius, generators=[r])

    def test_local_space(self):
        st = W.unramified(5, [[1, 0], [0, 5]], [[0, 1], [0, 0]])
        self.assertEqual(st.inertia_basis().shape, (2, 2))
        self.assertEqual(st.monodromy_rank, 1)
        self.assertEqual(st.euler_factor(), WeilDeligne.multiplicative(5).euler_factor())
        b = st.local_basis()
        self.assertEqual(st.frobenius @ b, b @ st.local_frobenius())
        self.assertEqual(st.monodromy @ b, Matrix([[0], [0]]))
        scaled = st.unramified_twist(Q("1/5"))
        self.assertEqual(scaled.euler_denominator(), (1, Q("-1/5")))
        with self.assertRaises(ValueError):
            scaled.euler_factor()
