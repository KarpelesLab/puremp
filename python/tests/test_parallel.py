import unittest

from puremp import Float, FloatMatrix, RoundingMode, parallel_threads


class WorkerTests(unittest.TestCase):
    def test_reductions(self):
        x = [Float("-1/3", 101), Float(1, 101)] * 8192
        self.assertGreaterEqual(parallel_threads(), 1)
        count = min(4, parallel_threads())
        for op, args in [(Float.sum, (x,)), (Float.dot, (x, x)),
                         (Float.weighted_sum, (x, x)), (Float.norm, (x,)),
                         (Float.mean, (x,)), (Float.mean_square, (x,)),
                         (Float.root_mean_square, (x,)),
                         (Float.logsumexp, (x[:128],))]:
            serial = op(*args, 45, RoundingMode.TOWARD_NEGATIVE)
            for n in {0, count}:
                result = op(*args, 45, RoundingMode.TOWARD_NEGATIVE, threads=n)
                self.assertEqual(result, serial)
                self.assertEqual(result.precision, 45)

    def test_matrix(self):
        a = FloatMatrix([range(32)] * 32)
        serial = a @ a
        self.assertEqual(tuple(a.matmul(a, threads=0)), tuple(serial))

    def test_invalid(self):
        with self.assertRaises(OverflowError):
            Float.sum([1], threads=-1)
        with self.assertRaises(ValueError):
            Float.dot([0], [1, 2], threads=0)
        with self.assertRaises(ValueError):
            Float.logsumexp([], threads=0)
