"""Interchange between MX blocks, separate byte planes, NumPy and ONNX."""
import pickle
import unittest

from puremp import FloatMatrix
from puremp.ml import FloatFormat as F, MxMatrix

try:
    import ml_dtypes
    import numpy as np
except ImportError:
    ml_dtypes = None
try:
    import onnx
except ImportError:
    onnx = None


class PlaneTests(unittest.TestCase):
    def test_short_rows(self):
        x = FloatMatrix([[1, 2, 3]] * 2)
        w = MxMatrix(x, F.E2M1, pad=True, scales=[127, 127])
        self.assertEqual(w.decode(), x)
        self.assertEqual(w.to_planes(), (bytes.fromhex("42 25 54"), bytes([127, 127])))
        self.assertEqual(w.to_planes(packed=False)[0], bytes([2, 4, 5] * 2))
        self.assertEqual(w.blocks_per_row, 1)
        self.assertEqual(pickle.loads(pickle.dumps(w)).to_bytes(), w.to_bytes())
        self.assertEqual(w.matmul_transposed(w), FloatMatrix([[14] * 2] * 2))
        for packed in [True, False]:
            e, s = w.to_planes(packed=packed)
            copy = MxMatrix.from_planes(F.E2M1, 2, 3, memoryview(e), s, packed=packed)
            self.assertEqual(copy.to_bytes(), w.to_bytes())
            with self.assertRaises(ValueError):
                MxMatrix.from_planes(F.E2M1, 2, 3, e, s[1:], packed=packed)
        with self.assertRaises(TypeError):
            w.to_planes(packed=1)
        with self.assertRaises(ValueError):
            MxMatrix.from_planes(F.E2M1, 1, 1, b"\x10", b"\x00")
        with self.assertRaises(ValueError):
            MxMatrix(x, F.E2M1, pad=True, scales=[127])

    @unittest.skipUnless(ml_dtypes and hasattr(ml_dtypes, "float8_e8m0fnu"), "needs ml_dtypes")
    def test_numpy(self):
        for f in [F.E2M1, F.E2M3, F.E3M2, F.E4M3FN, F.E5M2]:
            x = FloatMatrix([range(-17, 18), range(8, 43)])
            m = MxMatrix(x, f, pad=True)
            e, s = m.to_numpy_planes()
            self.assertEqual(s.shape, (2, 2))
            self.assertEqual(s.dtype, ml_dtypes.float8_e8m0fnu)
            self.assertEqual(e.shape, x.shape)
            u = MxMatrix.from_numpy_planes(e[::-1], s[::-1])
            self.assertEqual(u.to_bytes(), MxMatrix(FloatMatrix([range(8, 43), range(-17, 18)]),
                                                    f, pad=True).to_bytes())
            y = e.astype(np.float64) * np.repeat(s.astype(np.float64), 32, axis=1)[:, :35]
            self.assertEqual(FloatMatrix(y.tolist()), m.decode())
            with self.assertRaises(TypeError):
                MxMatrix.from_numpy_planes(e.astype(np.float32), s)
            with self.assertRaises(ValueError):
                MxMatrix.from_numpy_planes(e, s[:, :1])

    @unittest.skipUnless(onnx and onnx.IR_VERSION >= 14, "needs ONNX IR 14")
    def test_tensor_proto(self):
        for f in [F.E2M1, F.E2M3, F.E3M2, F.E4M3FN, F.E5M2]:
            w = MxMatrix(FloatMatrix([range(-16, 17)] * 3), f, pad=True)
            elements, scales = w.to_onnx("weights", "scale")
            self.assertEqual(elements.name, "weights")
            for t in [elements, scales]:
                onnx.checker.check_tensor(t)
                a = onnx.numpy_helper.to_array(t)
                self.assertEqual(onnx.numpy_helper.from_array(a).raw_data, t.raw_data)
            self.assertEqual(MxMatrix.from_onnx(elements, scales).to_bytes(), w.to_bytes())
            e, s = w.to_planes(packed=f.bit_width != 6)
            for t, data in [(elements, e), (scales, s)]:
                t.ClearField("raw_data")
                t.int32_data.extend(data)
                onnx.checker.check_tensor(t)
            self.assertEqual(MxMatrix.from_onnx(elements, scales).to_bytes(), w.to_bytes())
            elements.data_location = onnx.TensorProto.EXTERNAL
            with self.assertRaises(ValueError):
                MxMatrix.from_onnx(elements, scales)
