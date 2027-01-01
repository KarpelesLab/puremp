"""Numerical bindings with explicit precision and checked domains."""
import math
import unittest

from puremp import Float, RoundingMode


class ScalarTests(unittest.TestCase):
    def test_trigonometric_integrals(self):
        tiny = Float(1, 96).ldexp(-2000)
        self.assertEqual((-tiny).cin(), Float(1, 96).ldexp(-4002))
        for x in (tiny, Float(1), Float(1024)):
            for mode in RoundingMode:
                self.assertEqual(x.si_ci(137, mode), (x.si(137, mode), x.ci(137, mode)))
                self.assertEqual(x.shi_chi(137, mode), (x.shi(137, mode), x.chi(137, mode)))
        for op in (Float.ci, Float.chi, Float.si_ci, Float.shi_chi):
            for invalid in (-1, 0):
                with self.assertRaises(ValueError):
                    op(Float(invalid))

    def test_hyperbolic_ratios_and_pair(self):
        tiny = Float(1, 96).ldexp(-2000)
        self.assertEqual(tiny.coshm1(), Float(1, 96).ldexp(-4001))
        self.assertGreater(tiny.sinhc(rounding=RoundingMode.TOWARD_POSITIVE), 1)
        for method in (Float.tanhc, Float.asinhc):
            self.assertEqual(method(Float(0)), 1)
            self.assertLess(method(tiny, rounding=RoundingMode.TOWARD_NEGATIVE), 1)
        x = Float(-3, 80)
        for mode in RoundingMode:
            pair = x.sinh_cosh(137, mode)
            self.assertEqual(pair, (x.sinh(137, mode), x.cosh(137, mode)))
            self.assertEqual([y.precision for y in pair], [137, 137])

    def test_probability_transforms(self):
        x = Float(1000, 113)
        self.assertEqual(x.sigmoid(), 1)
        self.assertLess(x.sigmoid(rounding=RoundingMode.TOWARD_NEGATIVE), 1)
        self.assertLess(x.log_sigmoid(), 0)
        self.assertEqual(x.log_sigmoid(), -(-x).softplus())
        self.assertEqual(Float(0).sigmoid(), 0.5)
        self.assertEqual(Float(0.5).logit(), 0)
        self.assertEqual(Float(-3, 80).sigmoid(160).logit(80), -3)
        for invalid in (0, 1, -1, 2):
            with self.assertRaises(ValueError):
                Float(invalid).logit()

    def test_cancellation_near_zero(self):
        x = Float(1, 96).ldexp(-2000)
        leading = Float(-1, 96).ldexp(-4001)
        self.assertEqual(x.log1pmx(), leading)
        self.assertEqual(x.expm1mx(), -leading)
        self.assertEqual(x.cosm1(), leading)
        self.assertEqual(x.exprel(), 1)
        self.assertGreater(x.exprel(rounding=RoundingMode.TOWARD_POSITIVE), 1)
        self.assertEqual(Float(1).cospi_m1(), -2)
        self.assertEqual(Float(0).exprel(), 1)
        with self.assertRaises(ValueError):
            Float(-1).log1pmx()

    def test_shifted_bases_and_cardinal_sines(self):
        x = Float(1, 96).ldexp(-2000)
        self.assertEqual(x.exp2m1(180).log2p1(96), x)
        self.assertEqual(x.exp10m1(180).log10p1(96), x)
        self.assertEqual(Float(0).sinc(), 1)
        self.assertEqual(Float(3).sincpi(), 0)
        self.assertLess(x.sincpi(rounding=RoundingMode.TOWARD_NEGATIVE), 1)
        with self.assertRaises(ValueError):
            Float(-1).log2p1()

    def test_elementary(self):
        x = Float(0.25, 100)
        for name in ("exp2", "expm1", "log2", "log1p", "asin", "acos", "atan",
                     "sinh", "cosh", "tanh", "asinh", "atanh", "erf", "erfc"):
            expected = 2 ** 0.25 if name == "exp2" else getattr(math, name)(0.25)
            self.assertAlmostEqual(float(getattr(x, name)()), expected)
        self.assertEqual(x.pow(2), x ** 2)
        self.assertEqual(Float(3).hypot(Float(4, 120)).precision, 120)
        self.assertEqual(Float(1).atan2(1), Float.pi() / 4)
        self.assertEqual(Float(1).acosh(), 0)
        self.assertEqual(Float(2).cospi(), 1)
        self.assertEqual(Float(0.5).sinpi(), 1)
        self.assertEqual(Float(1.25, 3).fma(1.25, -1.5), 0.0625)
        self.assertLess(x.atan(10, RoundingMode.TOWARD_NEGATIVE),
                        x.atan(10, RoundingMode.TOWARD_POSITIVE))
        with self.assertRaises(ValueError):
            Float(2).asin()
        with self.assertRaises(TypeError):
            x.hypot("1")

    def test_constants_and_special_values(self):
        self.assertEqual(float(Float.e()), math.e)
        self.assertEqual(float(Float.ln2()), math.log(2))
        self.assertEqual(Float.euler_gamma(80).to_string(8), "0.57721566")
        self.assertEqual(Float.catalan(80).to_string(8), "0.91596559")
        self.assertEqual(Float(6).gamma(), 120)
        self.assertEqual(Float(2).ln_gamma(), 0)
        self.assertEqual(Float(0).zeta(), -0.5)
        with self.assertRaises(ValueError):
            Float(1).zeta()

    def test_distributions(self):
        one = Float(1, 128)
        t = Float(0.5)
        self.assertEqual(t.erf_inv(140).erf(128), t)
        self.assertEqual(t.erfc_inv(140).erfc(128), t)
        self.assertEqual(one.gamma_q(100), Float(-100, 128).exp())
        self.assertEqual(one.gamma_p(1), one.lower_incomplete_gamma(1))
        self.assertEqual(one.gamma_q(1), one.upper_incomplete_gamma(1))
        self.assertEqual(one.regularized_beta(2, t), 0.75)
        self.assertEqual(one.regularized_beta_complement(2, t), 0.25)
        self.assertEqual(one.incomplete_beta(2, t), 0.375)
        with self.assertRaises(ValueError):
            one.gamma_q(-1)


class MatrixTests(unittest.TestCase):
    def test_matrix_functions(self):
        from puremp import FloatMatrix
        a = FloatMatrix([[0, 2], [0, 0]], precision=144)
        e = a.exp()
        self.assertEqual(e, FloatMatrix([[1, 2], [0, 1]]))
        self.assertEqual(e.log(), a)
        self.assertEqual(e.precision, 144)
        self.assertEqual(e.log(precision=96).precision, 96)
        self.assertEqual(FloatMatrix([]).exp().shape, (0, 0))
        with self.assertRaises(ValueError):
            FloatMatrix([[1, 2]]).exp()
        with self.assertRaises(ValueError):
            FloatMatrix([[-1]]).log()
        with self.assertRaises(ValueError):
            e.log(max_steps=0)
        with self.assertRaises(OverflowError):
            e.log(max_steps=-1)

    def test_solvers_and_statistics(self):
        import pickle
        from puremp import FloatMatrix
        m = FloatMatrix([[4, 0], [0, 9]], precision=128)
        self.assertEqual(m.cholesky(), FloatMatrix([[2, 0], [0, 3]]))
        self.assertEqual(m.solve([8, 27]), FloatMatrix([[2], [3]]))
        self.assertEqual(m.solve([8, 27], 96).precision, 96)
        self.assertEqual(m.condition_number(), 2.25)
        self.assertEqual(m.pseudoinverse()[0, 0], 0.25)
        a = FloatMatrix([[1], [1], [1]], 96)
        self.assertEqual(a.least_squares([2, 3, 4])[0, 0], 3)
        self.assertEqual(pickle.loads(pickle.dumps(m)), m)
        self.assertEqual(m.T, m)
        b = FloatMatrix([[2, 4], [6, 8]])
        self.assertEqual(b.mean(), 5)
        self.assertEqual(b.variance(), 5)
        self.assertEqual(b.std_dev(), math.sqrt(5))
        self.assertEqual(b.median(), 5)
        self.assertEqual(b.quantile(0.25), 3.5)
        self.assertEqual(b.variance(sample=True), 20 / 3)
        with self.assertRaises(ValueError):
            b.cholesky()
        with self.assertRaises(ValueError):
            b.solve([1])
        with self.assertRaises(ValueError):
            FloatMatrix([[float('inf')]])
        with self.assertRaises(ValueError):
            FloatMatrix([]).mean()

    def test_numpy(self):
        try:
            import numpy as np
        except ImportError:
            self.skipTest("NumPy is optional")
        from puremp import FloatMatrix, Matrix
        a = np.array([[2**63 + 1, 4], [1, 2]], dtype=np.uint64)
        m = Matrix.from_numpy(a.T)
        self.assertEqual(m[0, 0], 2**63 + 1)
        self.assertEqual(m[1, 0], 4)
        self.assertEqual(Matrix.from_numpy(np.asarray(m)), m)
        self.assertEqual(np.asarray(m).dtype, object)
        x = FloatMatrix([[Float("1/3", 200), Float("1/7", 120)]])
        self.assertEqual(FloatMatrix.from_numpy(x.to_numpy())[0, 1].precision, 120)
        self.assertEqual(np.asarray(x, dtype=np.float64)[0, 0], 1/3)
        with self.assertRaises(ValueError):
            x.__array__(copy=False)
        for cls in (Matrix, FloatMatrix):
            for shape in [(0, 4), (2, 0)]:
                self.assertEqual(np.asarray(cls.from_numpy(np.empty(shape))).shape, shape)
            with self.assertRaises(ValueError):
                cls.from_numpy(np.zeros(2))
            with self.assertRaises(TypeError):
                cls.from_numpy(np.zeros((2, 2), dtype=complex))
