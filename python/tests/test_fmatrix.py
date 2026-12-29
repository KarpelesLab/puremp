"""Floating matrix arithmetic and numerical linear algebra."""
import unittest

from puremp import Float, FloatMatrix, RoundingMode


class FloatingArithmeticTests(unittest.TestCase):
    def test_operations(self):
        a = FloatMatrix([[2, 1], [4, 3]], 90)
        b = FloatMatrix([[1, 0], [1, 1]], 110)
        self.assertEqual((a + b).precision, 110)
        self.assertEqual(a + b - b, a)
        self.assertEqual(a @ b, FloatMatrix([[3, 1], [7, 3]]))
        self.assertEqual(a.sub(b, 71).precision, 71)
        self.assertEqual(a.add(b, 1, RoundingMode.TOWARD_ZERO)[0, 0], 2)
        self.assertEqual(a.matmul(b, 1, RoundingMode.TOWARD_POSITIVE)[0, 0], 4)

    def test_exact_products(self):
        huge = 2**120
        x = FloatMatrix([[huge + 1, -huge]], precision=128)
        y = FloatMatrix([[huge - 1], [huge]], precision=128)
        self.assertEqual(x.matmul(y, 2)[0, 0], -1)
        self.assertEqual(x @ y, FloatMatrix([[-1]]))

    def test_empty_and_errors(self):
        x = FloatMatrix([[], []])
        self.assertEqual((x.T @ x).shape, (0, 0))
        self.assertEqual(x @ x.T, FloatMatrix([[0, 0], [0, 0]]))
        self.assertEqual((x + x).shape, (2, 0))
        with self.assertRaises(ValueError):
            x @ x
        with self.assertRaises(ValueError):
            x + x.T
        with self.assertRaises(TypeError):
            x @ Float(1)
        with self.assertRaises(TypeError):
            x.sub(x, 80, 0)


class FactorTests(unittest.TestCase):
    def test_qr_svd(self):
        a = FloatMatrix([[3, 0], [0, 4], [0, 0]], precision=112)
        for x in (a, a.T):
            q, r = x.qr()
            self.assertEqual(q.shape, (x.rows, 2))
            self.assertEqual(r.shape, (2, x.cols))
            self.assertEqual(q @ r, x)
            u, s, vt = x.svd(164)
            self.assertEqual(s, (4, 3))
            self.assertEqual(x.singular_values(164, max_sweeps=0), s)
            self.assertEqual(x.singular_values()[0].precision, 112)
            self.assertEqual(s[0].precision, 164)
            self.assertEqual(u @ FloatMatrix([[s[0], 0], [0, s[1]]]) @ vt, x)
        for x in (FloatMatrix([[], []]), FloatMatrix([[], []]).T):
            self.assertEqual(x.qr()[0].shape, (x.rows, 0))
            self.assertEqual(x.svd()[1], ())
            self.assertEqual(x.singular_values(), ())
        with self.assertRaises(ValueError):
            FloatMatrix([[1, 1], [2, 1]]).svd(max_sweeps=0)
        with self.assertRaises(ValueError):
            FloatMatrix([[1, 1], [2, 1]]).singular_values(max_sweeps=0)

    def test_batched_least_squares(self):
        a = FloatMatrix([[1, 1]], 88)
        b = FloatMatrix([[6, 12]], 112)
        fit = a.least_squares(b)
        self.assertEqual(fit, FloatMatrix([[3, 6], [3, 6]]))
        self.assertEqual(fit.precision, 112)
        self.assertEqual(a.ridge_least_squares(b, 0), fit)
        ridge = a.ridge_least_squares(b, lambda_=Float(2, 144))
        self.assertEqual(ridge.precision, 144)
        self.assertEqual(ridge, FloatMatrix([[1, 2], [1, 2]]))
        self.assertEqual(a.ridge_least_squares([6], 2), FloatMatrix([[1], [1]]))
        self.assertEqual(a.ridge_least_squares(b, "2", precision=75).precision, 75)
        self.assertEqual(a.ridge_least_squares(FloatMatrix([[]]), 2).shape, (2, 0))
        empty = FloatMatrix([[], []]).T
        self.assertEqual(empty.ridge_least_squares([], 1), FloatMatrix([[0], [0]]))
        self.assertEqual(empty.least_squares(empty).shape, (2, 2))

    def test_fit_errors(self):
        a = FloatMatrix([[1, 1], [2, 1]], 112)
        for bad in (-1, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                a.ridge_least_squares([1, 2], bad)
        with self.assertRaises(ValueError):
            a.ridge_least_squares([1, 2], 2, max_sweeps=0)
        with self.assertRaises(ValueError):
            a.ridge_least_squares(FloatMatrix([[1, 2]]), 1)
        with self.assertRaises(ValueError):
            a.least_squares([1])
        with self.assertRaises(ValueError):
            a.solve(a)
        with self.assertRaises(OverflowError):
            a.ridge_least_squares(a, 2, max_sweeps=-1)

    def test_eigen(self):
        a = FloatMatrix([[0, -1], [1, 0]], 128)
        values, vectors = a.eigen()
        self.assertEqual(sorted(float(x.imag) for x in values), [-1, 1])
        for j, value in enumerate(values):
            x, y = vectors[0][j], vectors[1][j]
            self.assertEqual(-y, value * x)
            self.assertEqual(x, value * y)
            self.assertEqual(x.precision, 128)
        self.assertEqual(FloatMatrix([]).eigen(), ((), ()))
        with self.assertRaises(ValueError):
            FloatMatrix([[1, 2]]).eigen()

    def test_refined(self):
        a = FloatMatrix([[3, 0], [0, 1]], 72)
        result = a.solve_refined([1, 0], precision=4, max_iterations=0)
        self.assertEqual(result.iterations, 0)
        self.assertEqual(result.solution.precision, 4)
        self.assertGreaterEqual(result.residual_bound, 1 / 32)
        self.assertGreaterEqual(result.error_bound, 1 / 128)
        self.assertLess(result.error_bound, 1 / 8)
        exact = a.solve_refined(FloatMatrix([[3], [2]], 136))
        self.assertEqual(exact.solution.precision, 136)
        self.assertEqual(exact.residual_bound, 0)
        self.assertEqual(exact.error_bound, 0)
        with self.assertRaises(ValueError):
            FloatMatrix([[0]]).solve_refined([1])
        with self.assertRaises(OverflowError):
            a.solve_refined([1, 2], max_iterations=-1)
