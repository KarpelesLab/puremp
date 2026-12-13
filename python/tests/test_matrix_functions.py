"""Principal matrix functions and rectangular Sylvester systems."""
import unittest

from puremp import Float, FloatMatrix, Int


class MatrixFunctionTests(unittest.TestCase):
    def test_powers(self):
        a = FloatMatrix([[1, 8], [0, 1]], 128)
        self.assertEqual(a.sqrt(max_steps=0), FloatMatrix([[1, 4], [0, 1]]))
        self.assertEqual(a.sqrt(), a ** 0.5)
        self.assertEqual(a ** Int(-3), FloatMatrix([[1, -24], [0, 1]]))
        self.assertEqual(a.pow(Float("0.125", 192)).precision, 192)
        self.assertEqual(a.powi(3, 70).precision, 70)
        self.assertEqual(a.pow("0.125")[0, 1], 1)
        self.assertEqual(FloatMatrix([[-1]]) ** ((1 << 55) + 1), FloatMatrix([[-1]]))

    def test_rectangular_sylvester(self):
        a = FloatMatrix([[1, 1], [0, 2]], 128)
        b = FloatMatrix([[3]], 120)
        c = FloatMatrix([[6], [10]], 150)
        x = a.solve_sylvester(b, c, max_steps=0)
        self.assertEqual(x, FloatMatrix([[1], [2]]))
        self.assertEqual(x.precision, 150)
        self.assertEqual(a.solve_sylvester(b, c, 64).precision, 64)
        with self.assertRaises(ValueError):
            a.solve_sylvester(b, a)
        with self.assertRaises(TypeError):
            a.solve_sylvester([[3]], c)

    def test_domains(self):
        a = FloatMatrix([[-1]])
        with self.assertRaises(ValueError):
            a.sqrt()
        with self.assertRaises(ValueError):
            a.pow(0.5)
        with self.assertRaises(ValueError):
            FloatMatrix([[0]]).powi(-1)
        with self.assertRaises(OverflowError):
            a.powi(1 << 63)
        with self.assertRaises(OverflowError):
            a.sqrt(max_steps=-1)
        with self.assertRaises(TypeError):
            pow(a, 2, 5)
