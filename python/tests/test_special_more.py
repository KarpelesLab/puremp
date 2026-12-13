"""Certified inverse probabilities, Lambert W and elliptic functions."""
import math
import unittest

from puremp import Float, RoundingMode


class ExtendedSpecialTests(unittest.TestCase):
    def test_inverse_probabilities(self):
        shape = Float(2)
        q = Float(0.125, 88)
        for name, args in [
            ("gamma_p", ()), ("gamma_q", ()),
            ("regularized_beta", (3,)), ("regularized_beta_complement", (3,)),
        ]:
            with self.subTest(name=name):
                inverse = getattr(shape, name + "_inv")
                self.assertEqual(inverse(*args, q).precision, q.precision)
                root = inverse(*args, q, precision=128)
                result = getattr(shape, name)(*args, root, precision=88,
                                              rounding=RoundingMode.NEAREST)
                self.assertEqual(result, q)
        tiny = Float(2.0**-200, 96)
        self.assertEqual(Float(1).gamma_q_inv(tiny), -tiny.ln())
        self.assertEqual(float(shape.gamma_p_inv(1)), math.inf)
        self.assertEqual(float(shape.gamma_q_inv(0)), math.inf)
        self.assertEqual(shape.regularized_beta_inv(1, 0), 0)
        self.assertEqual(shape.regularized_beta_complement_inv(1, 0), 1)

    def test_real_branches_and_integrals(self):
        x = Float(-0.25, 96)
        # Independent mpmath values evaluated with 60 significant digits.
        for method, expected in [
            (x.lambert_w, "-0.35740295618138890306881110405590475331659"),
            (x.lambert_wm1, "-2.1532923641103496491690991500929813755362"),
            (x.ei, "-1.0442826344437381945364381612322822518915"),
            (x.fresnel_c, "-0.24975915035654318345922151780088572437814"),
            (x.fresnel_s, "-0.00817560023577775577810230886694277475249"),
        ]:
            with self.subTest(method=method.__name__):
                self.assertEqual(method(), Float(expected, 96))
        self.assertEqual((-x).e1(), -x.ei())

    def test_elliptic_parameter_and_argument_order(self):
        m = Float(0.25, 96)
        for method, args, expected in [
            (m.elliptic_k, (), "1.68575035481259604287120365779907698950"),
            (m.elliptic_e, (), "1.46746220933942715545979526699091613602"),
            (m.elliptic_pi, (0.75,), "3.45371951091874214022306594719053865627"),
            (m.elliptic_f, (2,), "2.17658770522106736724798779573885153215"),
            (m.incomplete_elliptic_e, (2,), "1.84279839710960681819526590769845083929"),
            (m.incomplete_elliptic_pi, (0.75, 2), "5.15080422916623127727400013106085450661"),
            (m.jacobi_sn, (2,), "0.96289817759827744257513989213743904198"),
            (m.jacobi_cn, (2,), "-0.26986496545108657925814161241846480527"),
            (m.jacobi_dn, (2,), "0.87647405831232622869315782901767782780"),
        ]:
            with self.subTest(method=method.__name__):
                value = method(*args)
                self.assertEqual(value, Float(expected, 96))
                self.assertLess(method(*args, 32, RoundingMode.TOWARD_NEGATIVE), value)
                self.assertGreater(method(*args, 32, RoundingMode.TOWARD_POSITIVE), value)

    def test_invalid_inputs(self):
        for method, args in [
            (Float(1).gamma_p_inv, (1.5,)), (Float(0).gamma_q_inv, (0.5,)),
            (Float(-1).lambert_w, ()), (Float(1).lambert_wm1, ()),
            (Float(0).ei, ()), (Float(-1).e1, ()),
            (Float(1).elliptic_k, ()), (Float(-1).elliptic_pi, (1,)),
            (Float(2).jacobi_sn, (1,)),
        ]:
            with self.subTest(method=method.__name__), self.assertRaises(ValueError):
                method(*args)
        with self.assertRaises(TypeError):
            Float(1).lambert_w(rounding=4)
        with self.assertRaises(TypeError):
            Float(0.5).elliptic_f("0.25")
