"""Arbitrary-precision Fourier transforms and signal products."""

import pickle
import unittest

from puremp import Complex, Float, FloatMatrix, fft


class FourierTests(unittest.TestCase):
    def test_ownership(self):
        a = Complex(1, 2, 99)
        v = fft.ComplexVector(iter([1j, a, 2**128 + 3, Float(1, 180)]))
        self.assertEqual(v.precision, 180)
        self.assertEqual(v[1], a)
        self.assertEqual(v[-2], 2**128 + 3)
        self.assertEqual(v[::-2], (1, a))
        self.assertIs(fft.ComplexVector(v), v)
        self.assertEqual(tuple(pickle.loads(pickle.dumps(v))), tuple(v))
        with self.assertRaises(IndexError):
            v[-5]
        with self.assertRaises(TypeError):
            v[1.2]
        self.assertEqual(fft.ComplexVector().precision, 0)

    def test_plan_round_trips(self):
        tol = Float(1, 160).ldexp(-135)
        for n in [0, 1, 2, 7, 8, 11, 19, 37, 74, 128]:
            plan = fft.FftPlan(n, 160)
            self.assertEqual((plan.length, plan.precision), (n, 160))
            x = tuple(i * 3 - 1 for i in range(n))
            bins = plan.rfft(iter(x))
            self.assertEqual(len(bins), n // 2 + 1 if n else 0)
            self.assertEqual(tuple(bins), tuple(fft.rfft(x, 160)))
            restored = plan.irfft(bins)
            self.assertEqual(restored, fft.irfft(bins, n))
            self.assertEqual(len(restored), n)
            for sample, exact in zip(restored, x):
                self.assertLess(abs(sample - exact), tol)
            values = [complex(i, -2 * i + 1) for i in range(n)]
            spectrum = plan.fft(values)
            inverse = pickle.loads(pickle.dumps(plan)).ifft(spectrum)
            self.assertEqual(tuple(inverse), tuple(fft.ifft(spectrum)))
            for sample, exact in zip(inverse, values):
                self.assertLess(abs(sample - exact), tol)

    def test_periodic(self):
        x = [1, 0, -1, 0]
        self.assertEqual(tuple(fft.fft(x)), (0, 2, 0, 2))
        self.assertEqual(fft.hilbert_transform(x), (0, 1, 0, -1))
        self.assertEqual(tuple(fft.analytic_signal(x)), (1, 1j, -1, -1j))
        self.assertEqual(fft.resample_real(x, 2), (1, -1))
        self.assertEqual(fft.resample_real([1, -1], 4), tuple(x))
        self.assertEqual(fft.resample_real(x, 0), ())
        self.assertEqual(fft.rfft(FloatMatrix([x], 180)).precision, 180)
        self.assertEqual(fft.resample_real([4, 3.5, Float(1).ldexp(-5000)], 1, 2), (3,))

    def test_cosine_and_sine(self):
        x = (1, 2, 7, -5, 3)
        for forward, inverse in [(fft.dct, fft.idct), (fft.dst_i, fft.idst_i),
                                 (fft.dst_ii, fft.idst_ii)]:
            y = forward(x, 128)
            self.assertEqual(y[0].precision, 128)
            for actual, expected in zip(inverse(y), x):
                self.assertLess(abs(actual - expected), Float(1, 128).ldexp(-118))
            self.assertEqual(forward([]), ())

    def test_linear_products(self):
        self.assertEqual(fft.convolve_real([1, 2, 3], [4, 5]), (4, 13, 22, 15))
        self.assertEqual(fft.correlate_real([1, 2, 3], [4, 5]), (5, 14, 23, 12))
        self.assertEqual(fft.autocorrelate_real([1, 2, 3]), (14, 8, 3))
        x = [1j, 1]
        self.assertEqual(tuple(fft.convolve(x, [1j])), (-1, 1j))
        self.assertEqual(tuple(fft.correlate(x, [1j])), (1, -1j))
        self.assertEqual(tuple(fft.autocorrelate(x)), (2, -1j))
        data = iter(x)
        self.assertEqual(tuple(fft.correlate(data, data)), (1j, 2, -1j))
        self.assertEqual(fft.convolve_real([], x[:0]), ())

    def test_validation(self):
        plan = fft.FftPlan(4, 80)
        for operation in (plan.fft, plan.ifft, plan.rfft, plan.irfft,
                          plan.hilbert_transform, plan.analytic_signal):
            with self.assertRaises(ValueError):
                operation([1])
        with self.assertRaises(ValueError):
            fft.rfft(FloatMatrix([[1, 2], [3, 4]]))
        with self.assertRaises(ValueError):
            fft.irfft([1j, 0, 0], 4)
        with self.assertRaises(ValueError):
            plan.irfft([0, 0, 1j])
        with self.assertRaises(ValueError):
            fft.irfft([1], 2**40)
        with self.assertRaises(ValueError):
            fft.resample_real([], 1)
        with self.assertRaises(TypeError):
            fft.dct([1j])
        with self.assertRaises(OverflowError):
            fft.FftPlan(-1, 80)
        with self.assertRaises(ValueError):
            fft.fft([float("nan")])


if __name__ == "__main__":
    unittest.main()
