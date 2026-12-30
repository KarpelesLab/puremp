"""Certified constants, pi digits, Machin identities and rational approximations."""
from fractions import Fraction
from itertools import repeat
import unittest

from puremp import (
    Float, Int, Rational, RationalApproximation, RoundingMode,
    best_pi, best_rational, verify_machin,
)


class PiTests(unittest.TestCase):
    def test_rounded_constants(self):
        for name, reference in [
            ("tau", "6.28318530717958647692528676655900576839433879875021"),
            ("sqrt_pi", "1.77245385090551602729816748334114518279754945612238"),
            ("inv_pi", "0.31830988618379067153776752674502872406891929148091"),
            ("golden_ratio", "1.61803398874989484820458683436563811772030917980576"),
            ("apery", "1.20205690315959428539973816151144999076498629234049"),
            ("glaisher", "1.28242712910062263687534256886979172776768892732500"),
            ("khinchin", "2.68545200106530644530971483548179569382038229399446"),
        ]:
            method = getattr(Float, name)
            self.assertEqual(method().precision, 53)
            for mode in RoundingMode:
                with self.subTest(name=name, mode=mode):
                    x = method(precision=113, rounding=mode)
                    self.assertEqual(x.precision, 113)
                    self.assertEqual(x, Float(reference, 113, mode))
                    self.assertEqual(x, Float.eval(name, 113, mode))

    def test_pi_series(self):
        for p in [1, 53, 257, 1024]:
            for mode in RoundingMode:
                self.assertEqual(Float.pi_machin(p, mode), Float.pi(p, mode))
                self.assertEqual(Float.pi_chudnovsky(p, mode), Float.pi(p, mode))
        with self.assertRaises(TypeError):
            Float.pi_chudnovsky(rounding=1)
        with self.assertRaises(ValueError):
            Float.apery(0)
        with self.assertRaises(ArithmeticError):
            Float.glaisher(32769)

    def test_digits(self):
        self.assertEqual(Float.pi_digits(0), "3")
        self.assertEqual(Float.pi_hex_digits(0), "3")
        self.assertEqual(Float.pi_digits(6), "3.141592")
        self.assertEqual(Float.pi_hex_digits(8), "3.243f6a88")
        self.assertEqual(Float.pi_hex_block(2**64 - 1, 0), "")
        self.assertEqual(Float.pi_hex_block(12, 6), "08d313")
        self.assertEqual(Float.pi_hex_block(1000, 70), Float.pi_hex_digits(1070)[1002:])
        with self.assertRaises(OverflowError):
            Float.pi_digits(-1)
        with self.assertRaises(OverflowError):
            Float.pi_hex_digits(2**32)
        with self.assertRaises(OverflowError):
            Float.pi_hex_block(2**64, 0)
        with self.assertRaises(ValueError):
            Float.pi_hex_block(0, 4097)
        with self.assertRaises(ValueError):
            Float.pi_digits(2**24 + 1)

    def test_machin_winding_and_validation(self):
        self.assertIs(verify_machin(iter([5, 239]), (Int(k) for k in [1, -4, 1])), True)
        self.assertIs(Float.verify_machin([5, 239], [9, -4, 1]), False)
        self.assertIs(verify_machin([], [0]), True)
        for ns, a in [([5], [1]), ([5], [1, 2, 3]), ([1], [1, -1]), ([], [2**20 + 1]),
                      (repeat(2), []), ([5], repeat(1))]:
            with self.assertRaises(ValueError):
                verify_machin(ns, a)
        with self.assertRaises(OverflowError):
            verify_machin([2**63], [1, 2])
        with self.assertRaises(OverflowError):
            verify_machin([], [-(2**63) - 1])
        with self.assertRaises(TypeError):
            verify_machin([2.0], [1, 2])

    def test_signed_error(self):
        self.assertEqual(best_pi(7), Rational(22, 7))
        self.assertEqual(Float.best_pi(Int(113)), Rational(355, 113))
        pi = Rational("3.141592653589793238462643383279502884197169399375105820974944592307816406286")
        limit = 2**90
        reference = Fraction(*pi.as_integer_ratio()).limit_denominator(limit)
        self.assertEqual(best_pi(limit), Rational(reference))
        for bound, expected in [(112, Rational(333, 106)), (113, Rational(355, 113))]:
            result = best_rational("pi", bound)
            self.assertIsInstance(result, RationalApproximation)
            self.assertTrue(all(isinstance(x, Rational) for x in result))
            self.assertEqual(result.value, expected)
            self.assertLessEqual(result.error_lower, pi - expected)
            self.assertGreaterEqual(result.error_upper, pi - expected)
            self.assertGreater(result.error_lower * result.error_upper, 0)
        self.assertEqual(Float.best_rational("golden_ratio", 314).value, Rational(377, 233))
        for bound in [0, -1, 2**4096]:
            with self.assertRaises(ValueError):
                best_pi(bound)
        for name in ["sin", "pi\0", "unknown"]:
            with self.assertRaises(ValueError):
                best_rational(name, 10)
        with self.assertRaises(TypeError):
            best_rational("pi", 1.5)
