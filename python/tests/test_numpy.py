"""NumPy object loops, broadcasting and exact conversion."""
import unittest

from puremp import Float, RoundingMode

try:
    import numpy as np
except ImportError:
    np = None
else:
    import puremp.numpy as mp


@unittest.skipIf(np is None, "NumPy is optional")
class NumPyTests(unittest.TestCase):
    def test_activations(self):
        x = mp.array([[-1], [0], [1]], 113)
        for fn, deriv, both in [(mp.gelu, mp.gelu_derivative, mp.gelu_and_derivative),
                                 (mp.silu, mp.silu_derivative, mp.silu_and_derivative)]:
            y, d = both(x)
            np.testing.assert_array_equal(y, fn(x))
            np.testing.assert_array_equal(d, deriv(x))
            self.assertEqual(d[0, 0].precision, 113)
        self.assertEqual(mp.sigmoid_derivative(x)[1, 0], .25)
        target = mp.array([0, .25, 1], 192)
        loss, grad = mp.binary_cross_entropy_with_logits_and_gradient(x, target)
        self.assertEqual(loss.shape, (3, 3))
        np.testing.assert_array_equal(loss, mp.binary_cross_entropy_with_logits(x, target))
        self.assertEqual(grad[1, 1], .25)
        self.assertEqual(grad[2, 0].precision, 192)

    def test_conversion(self):
        wide = 2**125 + 3
        a = mp.array([wide, 0.25, "0.1"], 160)
        self.assertEqual(a.dtype, object)
        self.assertEqual(a[0], wide)
        self.assertEqual(a[2], Float("0.1", 160))
        self.assertEqual(mp.array(a).shape, (3,))
        self.assertEqual(mp.array(a)[2].precision, 160)
        self.assertEqual(mp.array(np.empty((0, 3))).shape, (0, 3))
        self.assertEqual(mp.array(2).shape, ())
        self.assertEqual(mp.array(np.uint64(2**64-1), 64).item(), 2**64-1)
        self.assertEqual(mp.array(["0.3"], 2, RoundingMode.TOWARD_ZERO)[0], 0.25)
        if np.dtype(np.longdouble).itemsize > 8:
            with self.assertRaises(TypeError):
                mp.array([np.longdouble("1.05")])

    def test_numpy_ufuncs(self):
        a = mp.array(["0.1", "0.25"], 160)
        for op, method in [(np.sqrt, Float.sqrt), (np.log, Float.ln),
                           (np.sin, Float.sin), (np.arctan, Float.atan),
                           (np.arcsinh, Float.asinh), (np.log1p, Float.log1p)]:
            self.assertEqual(list(op(a)), [method(x) for x in a])
            self.assertEqual(op(a)[0].precision, 160)
        self.assertEqual(list(np.arctan2(a, a)), [x.atan2(x) for x in a])
        self.assertEqual(np.sum(a), a[0] + a[1])

    def test_sqrt_with_strict_invalid_handling(self):
        # The integer square root seed can exceed the signed 64-bit range.
        # Its conversion must not signal an invalid operation to NumPy.
        a = mp.array(["0.25", "1", "4"], 160)
        with np.errstate(invalid="raise"):
            self.assertEqual(np.sqrt(a).tolist(), [0.5, 1, 2])

    def test_special_functions(self):
        a = mp.array([[0], [1]], 180)
        b = mp.array([1, 2, 3], 100)
        out = mp.array([[-1, -1, -1], [-1, -1, -1]], 180)
        mp.fma(a, b, b, where=[[False], [True]], out=out)
        self.assertEqual(out.tolist(), [[-1, -1, -1], [2, 4, 6]])
        self.assertEqual(out[1, 1].precision, 180)
        self.assertEqual(mp.sinpi(a).tolist(), [[0], [0]])
        self.assertEqual(mp.cospi_m1(a).tolist(), [[0], [-2]])
        self.assertEqual(mp.logit(mp.array([0.5])).tolist(), [0])
        self.assertEqual(mp.sigmoid(a)[0, 0], 0.5)
        self.assertEqual(mp.log_sigmoid(b).tolist(), (-mp.softplus(-b)).tolist())
        s, c = mp.sinh_cosh(a)
        self.assertEqual(s.tolist(), np.sinh(a).tolist())
        self.assertEqual(c.tolist(), np.cosh(a).tolist())
        for name in ("exprel", "expm1mx", "cosm1", "log1pmx", "coshm1", "sinhc", "asinhc", "tanhc"):
            self.assertEqual(getattr(mp, name)(b).tolist(), [getattr(x, name)() for x in b])
        self.assertEqual(mp.sincpi(a).tolist(), [[1], [0]])
        self.assertEqual(mp.sinc(a)[1, 0], a[1, 0].sin())
        self.assertEqual(mp.log2p1(mp.exp2m1(b)).tolist(), [1, 2, 3])
        self.assertEqual(mp.log10p1(mp.exp10m1(b)).tolist(), [1, 2, 3])
        self.assertEqual(mp.zeta(mp.array([-2, -4])).tolist(), [0, 0])
        self.assertEqual(mp.regularized_beta(1, 2, mp.array(["0.5"]))[0], 0.75)
        self.assertEqual(mp.gamma(b).tolist(), [1, 1, 2])

    def test_trigonometric_integrals(self):
        x = mp.array([[1, 2], [3, 4]], 156)
        for pair, sine, cosine in [(mp.si_ci, mp.si, mp.ci), (mp.shi_chi, mp.shi, mp.chi)]:
            a, b = np.empty_like(x), np.empty_like(x)
            pair(x, out=(a, b))
            self.assertEqual(a.tolist(), sine(x).tolist())
            self.assertEqual(b.tolist(), cosine(x).tolist())
            self.assertEqual(b[0, 0].precision, 156)
        self.assertEqual(mp.cin(-x).tolist(), mp.cin(x).tolist())

    def test_axis_reductions(self):
        big = Float(2**200, 240)
        data = [[big, 1, -big], [3, 4, 0]]
        self.assertEqual(mp.sum(data, axis=-1, precision=8).tolist(), [1, 7])
        self.assertEqual(mp.sum(data, precision=8).precision, 8)
        self.assertEqual(mp.sum(data, axis=(1, 0), precision=8), 8)
        self.assertEqual(mp.sum(data, axis=(), precision=8).shape, (2, 3))
        self.assertEqual(mp.sum(3), 3)
        self.assertEqual(mp.sum(np.empty((0, 3)), axis=0).tolist(), [0, 0, 0])
        self.assertEqual(mp.sum(np.empty((0, 3)), axis=1).shape, (0,))
        self.assertEqual(mp.sum([2**100+3], precision=130), 2**100+3)
        self.assertEqual(mp.norm(data, axis=1, keepdims=True)[1, 0], 5)
        x = [[1, 7], [-1, -7]]
        self.assertEqual(mp.mean(x, axis=0).tolist(), [0, 0])
        self.assertEqual(mp.mean_square(x, axis=1, keepdims=True, precision=80).tolist(), [[25], [25]])
        self.assertEqual(mp.root_mean_square(x, precision=2, rounding=RoundingMode.TOWARD_POSITIVE), 6)
        with self.assertRaises(ValueError):
            mp.mean(np.empty((0, 3)), axis=0)
        self.assertEqual(mp.logsumexp([0, 0], precision=96), Float.ln2(96))
        self.assertEqual(mp.weighted_sum(data, [2, 1, 2], axis=1).tolist(), [1, 10])
        self.assertEqual(mp.sum([Float("1.25", 16)], precision=2,
                                rounding=RoundingMode.TOWARD_POSITIVE), 1.5)
        with self.assertRaises(ValueError):
            mp.sum(data, axis=(0, -2))
        with self.assertRaises((ValueError, IndexError)):
            mp.norm(data, axis=2)
        with self.assertRaises(ValueError):
            mp.logsumexp([])

    def test_signed_weighted_logarithms(self):
        data = [[10000, 10000], [2, 1], [1, 2]]
        row = mp.signed_logsumexp(data, [1, -1], axis=1, precision=96)
        d = Float(2).logsubexp(1, 96)
        self.assertEqual(row.tolist(), [None, (d, 1), (d, -1)])
        x = mp.signed_logsumexp([[2, 1]], [1, -1], keepdims=True, precision=96)
        self.assertEqual(x.shape, (1, 1))
        self.assertEqual(x[0, 0], (d, 1))
        self.assertEqual(mp.weighted_logsumexp([2, 1], [1, -1], precision=96), d)
        self.assertEqual(mp.weighted_logsumexp(data, [1, 0], axis=-1, precision=96).tolist(),
                         [10000, 2, 1])
        with self.assertRaises(ValueError):
            mp.weighted_logsumexp(data, [1, -1], axis=1)

    def test_products(self):
        a = np.arange(12).reshape(2, 2, 3)
        b = np.arange(12).reshape(2, 3, 2)
        for x, y in [(a, b), (a, b[0]), (a, b[0, :, 0]), (a[0, 0], b),
                     (a[0, 0], b[0, :, 0]), (a[:, None], b[None, :]),
                     (np.empty((2, 0)), np.empty((0, 3)))]:
            for op, ref in [(mp.matmul, np.matmul), (mp.dot, np.dot)]:
                out = op(x, y, precision=128)
                # NumPy 2.6 deprecates this high-rank dot layout.
                # tensordot keeps the original axis order explicitly.
                if ref is np.dot and np.ndim(x) >= 2 and np.ndim(y) > 2:
                    expected = np.tensordot(x, y, axes=([-1], [-2]))
                else:
                    expected = ref(x, y)
                self.assertEqual(np.shape(out), np.shape(expected))
                self.assertEqual(np.asarray(out).tolist(), expected.tolist())
        self.assertEqual(mp.dot(3, [1, 2]).tolist(), [3, 6])
        a = mp.array(["1.25", 1], 3)
        b = mp.array(["1.25", "-1.5"], 3)
        self.assertEqual(mp.dot(a, b), 0.0625)
        self.assertEqual(mp.matmul(a, b), 0.0625)
        with self.assertRaises(ValueError):
            mp.matmul(a, 2)
        with self.assertRaises(ValueError):
            mp.dot(a, [1])

    def test_more_ufuncs(self):
        a = mp.array([[0], [1]], 96)
        b = mp.array([1, 2], 130)
        self.assertEqual(mp.logsubexp(a, -b).shape, (2, 2))
        self.assertEqual(mp.logsubexp(a, -b)[0, 0], mp.log1mexp(-b)[0])
        self.assertEqual(mp.logaddexp(a, b).shape, (2, 2))
        self.assertEqual(mp.logaddexp(a, b)[1, 0].precision, 130)
        self.assertEqual(mp.atan2pi(a, b)[1, 0], 0.25)
        self.assertEqual(mp.erfcx(a)[0, 0], 1)
        self.assertEqual(mp.erfi(a)[0, 0], 0)
        self.assertEqual(mp.hypergeometric_2f1(-3, 1, 1, mp.array([1]))[0], 0.25)
