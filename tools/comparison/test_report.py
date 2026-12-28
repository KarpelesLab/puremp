"""Exercise workspace comparisons with synthetic measurements."""
import io
import unittest
from contextlib import redirect_stdout

from report import reuse_report


class ReuseTests(unittest.TestCase):
    def test_same_operation_and_size(self):
        add = ("rational.add", 256)
        warm = ("rational.add_reused", 256)
        other = ("rational.add", 1024)
        times = {add: {"puremp": 600.0}, warm: {"puremp": 400.0}, other: {"puremp": 900.0}}
        allocations = {add: (8, 1536, 640), warm: (1, 64, 32), other: (10, 2000, 880)}
        output = io.StringIO()
        with redirect_stdout(output):
            reuse_report(times, allocations, {(other, "puremp")})
        self.assertIn("| rational.add | 256 | 600.0 | 400.0 | 1.50× | 7 | 1,472 |", output.getvalue())
        self.assertNotIn("⚠", output.getvalue())

    def test_negative_savings_and_noisy_measurements(self):
        mul, warm = ("nat.mul", 256), ("nat.mul_reused", 256)
        times = {mul: {"puremp": 50.0}, warm: {"puremp": 100.0}}
        allocations = {mul: (1, 32, 32), warm: (2, 64, 32)}
        for noisy in (mul, warm):
            with self.subTest(noisy=noisy), redirect_stdout(io.StringIO()) as output:
                reuse_report(times, allocations, {(noisy, "puremp")})
                self.assertIn("| 0.50× ⚠ | -1 | -32 |", output.getvalue())

    def test_missing_baseline(self):
        with self.assertRaisesRegex(ValueError, "no ordinary operation"):
            reuse_report({("float.dot_reused", 53): {"puremp": 100}}, {}, set())


if __name__ == "__main__":
    unittest.main()
