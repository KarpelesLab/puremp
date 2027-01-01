"""Direct narrow-format rounding, packed matrices and reproducibility."""
import math
import pickle
import struct
import unittest

from puremp import Float, FloatMatrix, RoundingMode, parallel_threads
from puremp.ml import FloatFormat as F, FloatOverflow, MxMatrix


class FormatTests(unittest.TestCase):
    def test_decode(self):
        for fmt, bits in zip(F, [0x3ff0000000000000, 0x3f800000, 0x3c00, 0x3f80,
                                 0x3c, 0x38, 0xc, 8, 2]):
            self.assertEqual(fmt.encode(1), bits)
            self.assertEqual(fmt.decode(bits), 1)
            sign = 1 << (fmt.bit_width - 1)
            self.assertEqual(fmt.encode(-0.), sign)
            self.assertEqual(math.copysign(1., float(fmt.decode(sign))), -1.)
        for x in [0., -0., 2.**-24, 2.**-25, 1.0625, 65504., -33.125]:
            self.assertEqual(F.BINARY16.encode(x), int.from_bytes(struct.pack("<e", x), "little"))
        with self.assertRaises(ValueError):
            F.E2M1.decode(16)
        with self.assertRaises(OverflowError):
            F.BINARY64.decode(1 << 64)
        with self.assertRaises(TypeError):
            F.BINARY16.encode(1, rounding=0)

    def test_single_rounding(self):
        midpoint = Float("1.0625", 128)
        x = midpoint + Float(2.**-100, 128)
        self.assertEqual(float(x), float(midpoint))
        self.assertEqual(F.E4M3FN.quantize(midpoint), 1)
        self.assertEqual(F.E4M3FN.quantize(x), 1.125)
        self.assertEqual(F.E4M3FN.encode(x), 0x39)
        self.assertEqual(F.E4M3FN.encode(x, RoundingMode.TOWARD_ZERO), 0x38)
        self.assertEqual(F.E4M3FN.quantize(x).precision, 4)
        self.assertTrue(math.isnan(float(F.E4M3FN.quantize(500))))
        self.assertTrue(math.isinf(float(F.E5M2.quantize(70000))))
        with self.assertRaises(ValueError):
            F.E2M1.encode(8)
        for fmt, maximum in [(F.E2M1, 6), (F.E2M3, 7.5), (F.E3M2, 28),
                             (F.E4M3FN, 448), (F.E5M2, 57344)]:
            self.assertEqual(fmt.quantize(999999, overflow=FloatOverflow.SATURATE), maximum)
            self.assertEqual(fmt.quantize(-999999, overflow=FloatOverflow.SATURATE), -maximum)

    def test_blocks(self):
        xs = FloatMatrix([[1]*32 + [4]*32, [3]*64], 128)
        for fmt in [F.E2M1, F.E2M3, F.E3M2, F.E4M3FN, F.E5M2]:
            a = MxMatrix(xs, fmt)
            self.assertEqual(a.shape, xs.shape)
            self.assertEqual(a.format, fmt)
            self.assertEqual(a.decode(), xs)
            data = a.to_bytes()
            self.assertEqual(len(data), 4 * (1 + 4*fmt.bit_width))
            self.assertEqual(MxMatrix(xs, fmt, scales=a.scales).to_bytes(), data)
            self.assertEqual(MxMatrix.from_bytes(fmt, 2, 64, memoryview(data)).to_bytes(), data)
            self.assertEqual(pickle.loads(pickle.dumps(a)).to_bytes(), data)
            self.assertEqual(a.matmul_transposed(a), xs @ xs.T)
        self.assertEqual(MxMatrix(xs, F.E2M1).scales, bytes([125, 127, 126, 126]))

    def test_mixed_layers(self):
        a = MxMatrix(FloatMatrix([range(-32, 32)]*2), F.E4M3FN)
        b = MxMatrix(FloatMatrix([range(i, i+64) for i in range(5)]), F.E2M1)
        for m in RoundingMode:
            ref = a.decode().matmul(b.decode().T, 11, m)
            for n in {0, 1, min(3, parallel_threads())}:
                self.assertEqual(a.matmul_transposed(b, 11, m, threads=n), ref)

    def test_errors(self):
        x = FloatMatrix([[1]*32])
        with self.assertRaises(ValueError):
            MxMatrix(x, F.BINARY16)
        with self.assertRaises(TypeError):
            MxMatrix(x, 8)
        with self.assertRaises(ValueError):
            MxMatrix(FloatMatrix([[1]*31]), F.E5M2)
        for bad in [[], [255], [-1], [256], [1, 2]]:
            with self.assertRaises(ValueError):
                MxMatrix(x, F.E2M1, scales=bad)
        for bad in [bytes(16), bytes(18), bytes([255])*17]:
            with self.assertRaises(ValueError):
                MxMatrix.from_bytes(F.E2M1, 1, 32, bad)
        with self.assertRaises(TypeError):
            MxMatrix(x, F.E4M3FN).matmul_transposed(x)
