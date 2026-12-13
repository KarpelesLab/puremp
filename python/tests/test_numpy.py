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

    def test_special_functions(self):
        a = mp.array([[0], [1]], 180)
        b = mp.array([1, 2, 3], 100)
        out = mp.array([[-1, -1, -1], [-1, -1, -1]], 180)
        mp.fma(a, b, b, where=[[False], [True]], out=out)
        self.assertEqual(out.tolist(), [[-1, -1, -1], [2, 4, 6]])
        self.assertEqual(out[1, 1].precision, 180)
        self.assertEqual(mp.sinpi(a).tolist(), [[0], [0]])
        self.assertEqual(mp.zeta(mp.array([-2, -4])).tolist(), [0, 0])
        self.assertEqual(mp.regularized_beta(1, 2, mp.array(["0.5"]))[0], 0.75)
        self.assertEqual(mp.gamma(b).tolist(), [1, 1, 2])
