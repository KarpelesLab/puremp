"""Checked scalar arithmetic and single-rounding reductions."""
import unittest

from puremp import Float, RoundingMode


class CheckedArithmeticTests(unittest.TestCase):
    def test_scalars(self):
        two = Float(2, 80)
        self.assertEqual(two.checked_add(3), 5)
        self.assertEqual(two.checked_sub(3), -1)
        self.assertEqual(two.checked_mul(3), 6)
        self.assertEqual(two.checked_div(4), 0.5)
        self.assertEqual(two.checked_round(2).precision, 2)
        self.assertEqual(Float(-8).cbrt(), -2)
        self.assertEqual(Float(32).rootn(5), 2)
        self.assertEqual(Float(16).recip_sqrt(), 0.25)
        self.assertEqual(two.exp10().log10(), 2)
        self.assertEqual(two.agm(two), 2)
        for name in ("sqrt", "ln", "exp", "sin", "cos", "tan"):
            self.assertEqual(getattr(two, "checked_" + name)(), getattr(two, name)())
        with self.assertRaises(OverflowError):
            two.rootn(2**32)
        for f in (lambda: two.rootn(0), lambda: two.checked_div(0),
                  lambda: Float(-1).checked_sqrt(), lambda: Float(0).log10(),
                  lambda: Float(float("inf")).checked_add(1)):
            with self.assertRaises(ValueError):
                f()

    def test_reductions(self):
        huge = 2**1000
        self.assertEqual(Float.sum(x for x in (huge, 1, -huge)), 1)
        self.assertEqual(Float.dot([huge + 1, -huge], [huge - 1, huge], 3), -1)
        self.assertEqual(Float.sum([1, 0.125], 3, RoundingMode.TOWARD_POSITIVE), 1.25)
        self.assertEqual(Float.dot([], []), 0)
        self.assertEqual(Float.sum([]).precision, 53)
        self.assertEqual(Float.dot([Float(2, 91)], [3]).precision, 91)
        with self.assertRaises(ValueError):
            Float.dot([2], [])
        with self.assertRaises(ValueError):
            Float.sum([float("nan")])
        with self.assertRaises(TypeError):
            Float.sum([None])
