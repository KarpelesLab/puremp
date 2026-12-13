import math
import unittest

from puremp import Float
from puremp.numerics import integrate, solve_ivp


class NumericsTests(unittest.TestCase):
    def test_owned_arguments_and_precision(self):
        saved = []

        def square(x):
            saved.append(x)
            return x * x

        result = integrate(square, 1, 0, tolerance=Float(1, 160).ldexp(-128), precision=160)
        self.assertEqual(result.value, Float("-1/3", 160))
        self.assertEqual(result.evaluations, len(saved))
        self.assertTrue(all(0 <= float(x) <= 1 for x in saved))
        self.assertLessEqual(float(result.error), 1e-38)

    def test_ode(self):
        result = solve_ivp(lambda t, y: y, 0, 1, 1, tolerance=1e-10, precision=96)
        self.assertAlmostEqual(float(result.value), math.e, places=8)
        constant = Float(3, 90)
        for method in ("sdirk2", "bdf2"):
            result = solve_ivp(lambda t, y: constant, 0, 1, 2, method=method,
                               jacobian=lambda t, y: 0, tolerance=1e-10)
            self.assertAlmostEqual(float(result.value), 5)
            self.assertEqual(float(constant), 3)

    def test_callback_failure(self):
        error = RuntimeError("callback")
        calls = []

        def stop(*args):
            calls.append(args)
            raise error

        with self.assertRaises(RuntimeError) as caught:
            integrate(stop, 0, 1, tolerance=1e-8)
        self.assertIs(caught.exception, error)
        with self.assertRaises(RuntimeError):
            solve_ivp(lambda t, y: y, 0, 1, 1, method="bdf2",
                      jacobian=stop, tolerance=1e-6)
        self.assertEqual(len(calls), 2)
        self.assertEqual(float(calls[1][1]), 1)

    def test_invalid(self):
        for kwargs, exc in [({"method": "unknown"}, ValueError),
                            ({"method": "sdirk2"}, TypeError),
                            ({"jacobian": lambda t, y: 1}, ValueError),
                            ({"max_evaluations": -1}, OverflowError),
                            ({"max_evaluations": 0}, ValueError),
                            ({"max_evaluations": 1}, ArithmeticError)]:
            with self.assertRaises(exc):
                solve_ivp(lambda t, y: y, 0, 1, 1, tolerance=1e-6, **kwargs)
        with self.assertRaises(ArithmeticError):
            integrate(lambda t: t, 0, 1, tolerance=-1)
        with self.assertRaises(TypeError):
            integrate(lambda t: None, 0, 1, tolerance=1e-7)
