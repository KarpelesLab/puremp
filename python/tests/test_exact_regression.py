"""Exact rank decisions, affine solution sets and weighted fits."""
import gc
import unittest
from fractions import Fraction

from puremp import Matrix, Rational


class ExactRegression(unittest.TestCase):
    def test_matrix_equations(self):
        a = Matrix([[1, 2], [-1, 1]])
        c = Matrix([[4], [3]])
        b = Matrix([[2]])
        x = a.solve_sylvester(b, c)
        self.assertEqual(a @ x + x @ b, c)
        y = a.solve_stein([[2]], c)
        self.assertEqual(y - a @ y @ b, c)
        q = Matrix([[1, 0], [0, 1]])
        x = a.solve_continuous_lyapunov(q)
        self.assertEqual(a @ x + x @ a.T + q, q - q)
        y = a.solve_discrete_lyapunov(q)
        self.assertEqual(y, a @ y @ a.T + q)
        self.assertRaises(ValueError, q.solve_discrete_lyapunov, q)
        self.assertRaises(ValueError, q.solve_sylvester, [[-1]], c)
        self.assertRaises(ValueError, a.solve_stein, b, q)
        self.assertRaises(ValueError, c.solve_continuous_lyapunov, c)

    def test_polynomials_and_derivatives(self):
        a = Matrix([[1, 2], [0, 1]])
        e = Matrix([[1, 0], [3, 0]])
        p, q = (0, 0, 1), [0, 1]
        self.assertEqual(a.characteristic_polynomial(), (1, -2, 1))
        self.assertEqual(a.minimal_polynomial(), (1, -2, 1))
        self.assertEqual(a.minimal_polynomial_on([1, 0]), (-1, 1))
        self.assertEqual(a.minimal_polynomial_on(e), a.minimal_polynomial())
        self.assertEqual(a.evaluate_polynomial(iter(p)), a @ a)
        self.assertEqual(a.evaluate_polynomial([]), a - a)
        self.assertEqual(a.apply_polynomial(p, [1, 2]), Matrix([[9], [2]]))
        self.assertEqual(a.evaluate_rational_function(p, q), a)
        self.assertEqual(a.polynomial_jvp(p, e), a @ e + e @ a)
        self.assertEqual(a.polynomial_vjp(p, e), a.T @ e + e @ a.T)
        self.assertEqual(a.rational_function_jvp(p, q, e), e)
        self.assertEqual(a.rational_function_vjp(p, q, e), e)
        self.assertEqual(Matrix([]).minimal_polynomial(), (1,))
        self.assertRaises(ValueError, Matrix([]).characteristic_polynomial)
        self.assertRaises(ValueError, a.evaluate_polynomial, e)
        self.assertRaises(ValueError, a.minimal_polynomial_on, [1])
        self.assertRaises(ValueError, a.evaluate_rational_function, p, [-1, 1])
        self.assertRaises(ValueError, a.polynomial_jvp, p, Matrix([[1, 2]]))
        self.assertRaises(ValueError, a.rational_function_vjp, p, [], e)
        self.assertRaises(TypeError, a.evaluate_polynomial, '123')

    def test_singular_dynamics(self):
        a = Matrix([[0, 2, 0], [0, 0, 0], [0, 0, 5]])
        self.assertEqual(a.image_and_kernel(), (a.image_basis(), a.right_kernel_basis()))
        self.assertEqual(a.jordan_block_lengths(5), (1,))
        b, lengths = a.jordan_chains()
        self.assertEqual(lengths, (2,))
        self.assertEqual(a @ b, b @ Matrix([[0, 1], [0, 0]]))
        self.assertEqual(a.jordan_chains(10)[0].shape, (3, 0))
        self.assertEqual(a.jordan_block_lengths(10), ())
        d, index = a.drazin_inverse()
        self.assertEqual(index, 2)
        self.assertEqual(d[2, 2], Rational(1, 5))
        self.assertEqual(a @ d, a.spectral_projector(5))
        with self.assertRaises(ValueError):
            a.group_inverse()
        self.assertEqual(d.group_inverse()[2, 2], 5)
        m = Matrix([[0, 1]])
        for f in (m.group_inverse, m.jordan_chains, m.jordan_block_lengths,
                  m.drazin_inverse, m.spectral_projector):
            with self.assertRaises(ValueError):
                f()

    def test_factorizations_and_ownership(self):
        a = Matrix([[0, 0, 2, 4], [0, 1, 2, 3], [0, 2, 4, 6]])
        r, pivots = a.rref()
        self.assertEqual(pivots, (1, 2))
        self.assertEqual(r, Matrix([[0, 1, 0, -1], [0, 0, 1, 2], [0, 0, 0, 0]]))
        self.assertEqual(a.skeleton_indices(), ((1, 0), pivots))
        c, d = a.rank_factorization()
        self.assertEqual(c, a.image_basis())
        self.assertEqual(c @ d, a)
        b = Matrix([[4, 2], [1, 2], [2, 4]])
        x, k = a.solve_affine(b)
        self.assertEqual(k, a.right_kernel_basis())
        self.assertEqual(a @ x, b)
        self.assertEqual(a @ k, Matrix([[0, 0]] * 3))
        self.assertEqual(c @ c.solve_columns(b), b)
        with self.assertRaises(ValueError):
            a.solve_columns(b)
        with self.assertRaises(ValueError):
            a.solve_affine([1, 2, 3])
        del a, x, c
        gc.collect()
        self.assertEqual(k.shape, (4, 2))
        self.assertEqual(d[1, 3], 2)

    def test_regression(self):
        a = Matrix([[0, 0, 0], [1, 2, 1], [2, 4, 2]])
        p = a.pseudoinverse()
        self.assertEqual(a @ p @ a, a)
        self.assertEqual(p @ a @ p, p)
        self.assertEqual(a.column_projector(), a @ p)
        self.assertEqual(a.row_projector(), p @ a)
        self.assertEqual(a.leverage_scores(), (0, Rational("1/5"), Rational("4/5")))
        self.assertEqual(sum(a.leverage_scores()), a.rank())
        b = [9, 2, 4]
        x = a.least_squares(iter(b))
        self.assertEqual(x, p @ Matrix([b]).T)
        self.assertEqual(a.least_squares(b, weights=(i for i in [0, 1, 0])), x)
        self.assertEqual(a.ridge_least_squares(b, 2)[0, 0], Rational("5/17"))
        self.assertEqual(a.ridge_least_squares(b, Fraction(2), weights=[0, 1, 0])[0, 0],
                         Rational("1/5"))
        self.assertEqual(a.ridge_least_squares(a, 0), a.row_projector())
        for w in ([-1, 0, 1], [1], Matrix([[1, 1, 1]])):
            with self.assertRaises(ValueError):
                a.least_squares(b, weights=w)
        with self.assertRaises(ValueError):
            a.ridge_least_squares(b, -1)
        with self.assertRaises(ValueError):
            a.least_squares(b[:2])
        with self.assertRaises(TypeError):
            a.least_squares("123")

    def test_empty(self):
        a = Matrix([[], [], []]).T
        self.assertEqual(a.shape, (0, 3))
        self.assertEqual(a.rref(), (a, ()))
        self.assertEqual(a.skeleton_indices(), ((), ()))
        c, d = a.rank_factorization()
        self.assertEqual(c @ d, a)
        self.assertEqual(a.least_squares([], weights=[]), Matrix([[0]] * 3))
        self.assertEqual(a.leverage_scores(), ())
        self.assertEqual(a.pseudoinverse(), a.T)
        self.assertEqual(a.T.solve_columns([0, 0, 0]).shape, (0, 1))
        self.assertEqual(a.solve_affine([])[1], Matrix([[1, 0, 0], [0, 1, 0], [0, 0, 1]]))
