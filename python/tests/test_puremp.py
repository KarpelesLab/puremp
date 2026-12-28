"""Integration tests against a real shared library built with --features ffi."""

import copy
import gc
import math
import pickle
import unittest
import weakref
from unittest.mock import patch

import puremp
from puremp import Decimal, Float, Int, Rational, Rounding, RoundingMode


class IntegerTests(unittest.TestCase):
    def test_large_values(self):
        # More than Python's default limit on integer-to-decimal conversion.
        n = 2**17000 + 3
        self.assertEqual(int(Int(n)), n)
        self.assertEqual(int(Int(-n)), -n)
        self.assertEqual(int(Int(n) * 7 - 11), n * 7 - 11)
        self.assertEqual(Int(str(Int(n))), n)
        self.assertEqual([1, 2, 3][Int(-1)], 3)

    def test_division_conventions(self):
        for a in (-7, -6, -2, 0, 2, 6, 7):
            for b in (-3, 3):
                with self.subTest(a=a, b=b):
                    x, y = Int(a), Int(b)
                    self.assertEqual(divmod(x, b), divmod(a, b))
                    self.assertEqual(divmod(a, y), divmod(a, b))
                    self.assertEqual(x // y, a // b)
                    self.assertEqual(a // y, a // b)
                    self.assertEqual(x % y, a % b)
                    self.assertEqual(a % y, a % b)
                    q = math.trunc(a / b)
                    self.assertEqual(x.div_trunc(y), q)
                    self.assertEqual(x.rem_trunc(y), a - b * q)
                    self.assertEqual(x / b, Rational(a, b))
                    self.assertEqual(a / y, Rational(a, b))

    def test_number_theory(self):
        self.assertEqual(Int(-42).gcd(12), 6)
        self.assertEqual(Int(12345).isqrt(), math.isqrt(12345))
        self.assertEqual(Int(2) ** 256, 2**256)
        self.assertEqual(Int(-1) ** (2**64 - 1), -1)
        for modulus in (-17, -1, 1, 17):
            e = 2**90 + 1
            self.assertEqual(Int(-5).modpow(Int(e), modulus), pow(-5, e, abs(modulus)))
            self.assertEqual(pow(Int(-5), e, modulus), pow(-5, e, modulus))

    def test_invalid_operations(self):
        with self.assertRaises(ValueError):
            Int(-1).isqrt()
        with self.assertRaises(ValueError):
            Int(2).modpow(-1, 3)
        with self.assertRaises(ZeroDivisionError):
            Int(2).modpow(3, 0)
        with self.assertRaises(ZeroDivisionError):
            Int(2) // 0
        with self.assertRaises(ZeroDivisionError):
            Int(2) % 0
        for exponent in (-1, 2**32, 2**64):
            with self.assertRaises(OverflowError):
                Int(2) ** exponent


class RationalTests(unittest.TestCase):
    def test_exact(self):
        self.assertEqual(str(Rational(15, -20)), "-3/4")
        self.assertEqual(Rational("1.5") + Rational(-3, 2), 0)
        self.assertEqual(Rational(1, 2) / Int(3), Rational(1, 6))
        self.assertEqual(2 / Rational(1, 3), 6)
        self.assertEqual(Int(1) - Rational("3/4"), Rational(1, 4))
        self.assertEqual(abs(Rational("-1/2")), Rational("0.5"))

    def test_reduced_parts_and_signed_powers(self):
        r = Rational(14, -21)
        n, d = r.numerator, r.denominator
        self.assertIsInstance(n, Int)
        self.assertIsInstance(d, Int)
        self.assertEqual(r.as_integer_ratio(), (-2, 3))
        self.assertEqual(Rational(2**17000, 3).as_integer_ratio(), (2**17000, 3))
        self.assertEqual(r.square(), Rational(4, 9))
        self.assertEqual(r.reciprocal(), Rational(-3, 2))
        self.assertEqual(r ** Int(-3), Rational(-27, 8))
        self.assertEqual(r ** 4, Rational(16, 81))
        self.assertEqual(Rational(0) ** 0, 1)
        self.assertEqual(Rational(-1) ** (-(2**31)), 1)
        with self.assertRaises(OverflowError):
            r ** 2**31
        with self.assertRaises(OverflowError):
            Rational(5, 2) ** (-(2**31))
        with self.assertRaises(TypeError):
            r ** 2.5
        with self.assertRaises(TypeError):
            pow(r, 3, 7)
        with self.assertRaises(ZeroDivisionError):
            Rational(0) ** -1
        with self.assertRaises(ZeroDivisionError):
            Rational(0).reciprocal()
        del r
        self.assertEqual((n, d), (-2, 3))

    def test_exact_integer_and_decimal_rounding(self):
        from fractions import Fraction
        for n in (-15, -7, -5, -1, 0, 1, 5, 7, 15, 2**250 + 1):
            for d in (2, 3, 10):
                r, ref = Rational(n, d), Fraction(n, d)
                for op in (int, math.trunc, math.floor, math.ceil, round):
                    self.assertIsInstance(op(r), int)
                    self.assertEqual(op(r), op(ref))
                for places in (-1, 0, 1, 2):
                    rounded = round(r, places)
                    self.assertIsInstance(rounded, Rational)
                    self.assertEqual(rounded.as_integer_ratio(), round(ref, places).as_integer_ratio())

    def test_binary64(self):
        self.assertNotEqual(Rational(0.1), Rational("0.1"))
        for value in (0.1, -2.5, 5e-324, 1.7976931348623157e308):
            self.assertEqual(Rational(value), Rational(*value.as_integer_ratio()))
            self.assertEqual(float(Rational(value)), value)
        for value in (math.nan, math.inf, -math.inf):
            with self.assertRaises(ValueError):
                Rational(value)

    def test_zero_divisor(self):
        with self.assertRaises(ZeroDivisionError):
            Rational(1, 0)
        with self.assertRaises(ZeroDivisionError):
            Rational(1) / 0


class BinaryFloatTests(unittest.TestCase):
    def test_directed_rounding(self):
        for sign in (1, -1):
            values = [sign, sign, 1.5 if sign > 0 else -1, 1 if sign > 0 else -1.5, sign * 1.5]
            for mode, want in zip(RoundingMode, values):
                with self.subTest(sign=sign, mode=mode):
                    self.assertEqual(Float(1.25 * sign, 2, mode), want)
                    self.assertEqual(Float(Rational(sign * 5, 4), 2, mode), want)
                    self.assertEqual(Float(Float(sign * 1.25), 2, mode), want)
                    self.assertEqual(Float(sign * 5).div(4, 2, mode), want)

    def test_operators(self):
        x = Float("1/4", precision=120)
        self.assertEqual(x.precision, 120)
        self.assertEqual((Float(1, 3) + x).precision, 120)
        self.assertEqual((Float(1, 3) + 2).precision, 3)
        self.assertEqual(1 - x, 0.75)
        self.assertEqual(1 / x, 4)
        self.assertEqual(x.add(1, 2, RoundingMode.AWAY_FROM_ZERO), 1.5)
        self.assertEqual(x.sub(1, 2), -0.75)
        self.assertEqual(x.mul(5, 2), 1)
        self.assertEqual(Float(1, 2).sub(1.25), -0.25)
        self.assertNotEqual(Float(1, 1), 1.25)
        self.assertNotEqual(Float(2**100, 1), 2**100 + 1)
        self.assertEqual(str(Float("0.1", 120)), "0.1")
        self.assertNotEqual(Float("0.1", 120), Float(0.1, 120))
        self.assertEqual(Float("1.25").to_string(1), "1.3")

    def test_functions(self):
        self.assertEqual(Float.pi(128).to_string(20), "3.14159265358979323846")
        x = Float(2, 120)
        for func in ("sqrt", "ln", "exp", "sin", "cos", "tan"):
            actual = getattr(x, func)(96)
            self.assertEqual(actual.precision, 96)
            expected = getattr(math, "log" if func == "ln" else func)(2)
            self.assertAlmostEqual(float(actual), expected, places=14)

    def test_tangent_rounding_and_special_values(self):
        x = Float(1, 120)
        self.assertEqual(x.tan().precision, 120)
        self.assertEqual(x.tan(3, RoundingMode.TOWARD_NEGATIVE), 1.5)
        self.assertEqual(x.tan(3, RoundingMode.TOWARD_POSITIVE), 1.75)
        self.assertEqual(Float(-0.0, 70).tan().to_exact_string(), "-0@70")
        self.assertTrue(math.isnan(float(Float(math.inf).tan())))
        self.assertTrue(math.isnan(float(Float(-1).ln())))
        self.assertEqual(float(Float(0).ln()), -math.inf)
        self.assertEqual(Float(-math.inf).exp(), 0)
        with patch.object(puremp._f, "tan", None):
            with self.assertRaisesRegex(NotImplementedError, "shared library"):
                x.tan()

    def test_elementary_limits(self):
        # Trig reduction needs more than the default checked Rust budget of
        # 4096 extra bits, but fits the larger convenience-method budget.
        x = Float.from_exact_string("1p5000@1")
        self.assertEqual(x.tan(64).precision, 64)
        too_large = Float.from_exact_string("1p70000@1")
        for function in (too_large.exp, too_large.sin, too_large.cos, too_large.tan):
            with self.assertRaises(ArithmeticError):
                function(80)
        with self.assertRaises(ArithmeticError):
            Float(2).ln(1 << 30)

    def test_specials(self):
        nan = Float(0) / 0
        self.assertNotEqual(nan, nan)
        self.assertFalse(nan <= 0 or nan >= 0)
        self.assertTrue(math.isnan(float(nan)))
        self.assertTrue(math.isinf(float(Float(1) / 0)))
        negative_zero = Float(-0.0, 200)
        self.assertEqual(str(negative_zero), "-0")
        self.assertEqual(Float("-0.00", 200).to_exact_string(), "-0@200")
        self.assertEqual(negative_zero.to_string(2), "-0.00")
        self.assertEqual(abs(negative_zero).to_exact_string(), "0@200")
        self.assertEqual(math.copysign(1, float(negative_zero)), -1)
        for exp in (-10**12, 10**12):
            exact = f"1p{exp}@1"
            x = Float.from_exact_string(exact)
            self.assertEqual(str(x), exact)
            with self.assertRaises(OverflowError):
                x.to_string(0)


class DecimalTests(unittest.TestCase):
    def test_scale(self):
        x = Decimal("1.50")
        self.assertEqual(str(x + 1), "2.50")
        self.assertEqual(str(2 - x), "0.50")
        self.assertEqual(str(x * x), "2.2500")
        self.assertEqual(str(x**3), "3.375000")
        self.assertEqual(x, Decimal("15e-1"))
        self.assertEqual(float(x), 1.5)
        self.assertEqual(str(Decimal("1.20e30000000000")), "1.20e30000000000")

    def test_rounding(self):
        self.assertEqual(str(Decimal(1).div(3, 6)), "0.333333")
        self.assertEqual(str(Decimal(2).sqrt(6)), "1.41421")
        expected = ("-1.2", "-1.2", "-1.2", "-1.3", "-1.3", "-1.3", "-1.2")
        for mode, want in zip(Rounding, expected):
            self.assertEqual(str(Decimal("-1.25").quantize(-1, mode)), want)
            self.assertEqual(str(Decimal(-5).div_quantized(4, -1, mode)), want)
        with self.assertRaises(ZeroDivisionError):
            Decimal(2).div(0, 3)
        with self.assertRaises(ZeroDivisionError):
            Decimal(2).div_quantized(0, -2)
        with self.assertRaises(ValueError):
            Decimal(-1).sqrt(5)


class BindingTests(unittest.TestCase):
    def test_input_validation(self):
        for constructor in (Int, Rational, Float, Decimal, Float.from_exact_string):
            for text in ("", "bad", "12\0x", "1p1@1\0x"):
                with self.assertRaises(ValueError):
                    constructor(text)
        with self.assertRaises(TypeError):
            Decimal(0.1)
        with self.assertRaises(TypeError):
            Decimal(1) / 2
        with self.assertRaises(TypeError):
            Float(1).add(Decimal(2))
        with self.assertRaises(TypeError):
            Decimal(1).div(2, 3, RoundingMode.NEAREST)
        with self.assertRaises(TypeError):
            Float(1, 10, Rounding.HALF_EVEN)
        with self.assertRaises(TypeError):
            Float(1, 10, 0)
        with self.assertRaises(TypeError):
            Float(1, 10.5)

    def test_checked_widths(self):
        for precision in (-1, 0):
            with self.assertRaises(ValueError):
                Float(1, precision)
            with self.assertRaises(ValueError):
                Decimal(1).div(2, precision)
        with self.assertRaises(OverflowError):
            Float(1, 2**32)
        with self.assertRaises(OverflowError):
            Float.from_exact_string("1p0@4294967296")
        with self.assertRaises(ValueError):
            Float.from_exact_string("1p0@0")
        with self.assertRaises(OverflowError):
            Float(2).to_string(-1)
        with self.assertRaises(OverflowError):
            Decimal(1).sqrt(2**32)
        with self.assertRaises(OverflowError):
            Decimal(1) ** (2**32)
        for exponent in (-(2**63) - 1, 2**63):
            with self.assertRaises(OverflowError):
                Decimal(1).quantize(exponent)
            with self.assertRaises(OverflowError):
                Decimal(1).div_quantized(2, exponent)

    def test_immutable_owned_values(self):
        values = [
            Int(2**200), Rational(5, 17), Float.pi(144), Float(-0.0, 37), Float(math.nan, 83),
            Decimal("1.250"), Decimal("0.00"), Decimal("0e8"), Decimal("12e9223372036854775807"),
        ]
        for x in values:
            self.assertIs(copy.copy(x), x)
            self.assertIs(copy.deepcopy(x), x)
            with self.assertRaises(AttributeError):
                x._Number__address = 1
            with self.assertRaises(AttributeError):
                del x._Number__address
            for protocol in (0, pickle.HIGHEST_PROTOCOL):
                restored = pickle.loads(pickle.dumps(x, protocol))
                self.assertIsNot(restored, x)
                self.assertEqual(repr(restored), repr(x))

    def test_release_once(self):
        with patch.object(puremp._i, "free", wraps=puremp._i.free) as release:
            x = Int(123)
            alias = copy.deepcopy(x)
            ref = weakref.ref(x)
            with patch.object(puremp, "_free_string", wraps=puremp._free_string) as free_string:
                self.assertEqual(str(x), "123")
                free_string.assert_called_once()
            del x
            gc.collect()
            release.assert_not_called()
            del alias
            gc.collect()
            self.assertIsNone(ref())
            release.assert_called_once()


if __name__ == "__main__":
    unittest.main()
