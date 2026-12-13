#!/usr/bin/env python3
"""Compare checked puremp special functions with optional mpmath references."""

import argparse
from fractions import Fraction
import random

from differential import BINARY, TWO, binary

try:
    import mpmath as mp
except ImportError as exc:
    raise SystemExit("Install mpmath in the development environment for this check") from exc
from puremp import Float, RoundingMode


def exact_result(value, bits):
    """Recover the exact dyadic from the wrapper, preserving its full precision."""
    significand, _, precision = value.to_exact_string().partition("@")
    if int(precision) != bits:
        raise AssertionError(f"wanted {bits} bits, got {precision}")
    digits, _, exponent = significand.partition("p")
    return int(digits) * TWO ** int(exponent or 0)


def reference(evaluate, bits):
    """Require agreement at two working precisions in every rounding mode."""
    previous = None
    for guard in (192, 288, 512, 1024):
        with mp.workprec(bits + guard):
            value = evaluate()
            if not mp.isfinite(value):
                raise ArithmeticError(f"nonfinite mpmath reference {value}")
            mantissa, exponent = mp.frexp(value)
            integer = int(mp.ldexp(mantissa, mp.mp.prec))
            rational = Fraction(integer) * TWO ** (exponent - mp.mp.prec)
            result = [binary(rational, bits, mode) for mode in BINARY]
            if result == previous:
                return result
            previous = result
    raise ArithmeticError("inconsistent mpmath reference at 1024 extra bits")


def fixed():
    # Include a tiny far tail, arguments near the zeta pole and a Bessel
    # cancellation. Each input is an exact binary64 number.
    yield "gamma_q", 0.5, (4096,), lambda: mp.erfc(64)
    yield "erfc_inv", 2.0**-100, (), lambda: mp.erfinv(1 - mp.mpf(2)**-100)
    yield "riemann_zeta", 1 + 2.0**-45, (), lambda: mp.zeta(1 + mp.mpf(2)**-45)
    yield "riemann_zeta", -2 - 2.0**-48, (), lambda: mp.zeta(-2 - mp.mpf(2)**-48)
    yield "bessel_k", 56, (0,), lambda: mp.besselk(0, 56)
    yield "airy_ai", 32, (), lambda: mp.airyai(32)
    yield "polylog", 1 - 2.0**-50, (2,), lambda: mp.polylog(2, 1 - mp.mpf(2)**-50)
    yield "polylog", -5, (3,), lambda: mp.polylog(3, -5)


def sample(rng):
    # Odd dyadics avoid integral shapes, poles and most exact rational
    # answers. Both libraries receive the same inputs.
    a, b = ((2 * rng.randrange(80) + 1) / 16 for _ in range(2))
    x = rng.randrange(1, 1025) / 32
    t = (2 * rng.randrange(256) + 1) / 512
    yield "gamma_p", a, (x,), lambda: mp.gammainc(a, 0, x, regularized=True)
    yield "gamma_q", a, (x,), lambda: mp.gammainc(a, x, mp.inf, regularized=True)
    yield "lower_incomplete_gamma", a, (x,), lambda: mp.gammainc(a, 0, x)
    yield "upper_incomplete_gamma", a, (x,), lambda: mp.gammainc(a, x, mp.inf)
    yield "regularized_beta", a, (b, t), lambda: mp.betainc(a, b, 0, t, regularized=True)
    yield "regularized_beta_complement", a, (b, t), lambda: mp.betainc(b, a, 0, 1 - t, regularized=True)
    yield "incomplete_beta", a, (b, t), lambda: mp.betainc(a, b, 0, t)
    yield "erf_inv", 2 * t - 1, (), lambda: mp.erfinv(2 * t - 1)
    yield "erfc_inv", 2 * t, (), lambda: mp.erfinv(1 - 2 * t)
    s = (2 * rng.randrange(-48, 48) + 1) / 16
    yield "riemann_zeta", s, (), lambda: mp.zeta(s)
    yield "hurwitz_zeta", s, (a,), lambda: mp.zeta(s, a)
    yield "digamma", s, (), lambda: mp.digamma(s)
    k = rng.randrange(1, 7)
    yield "polygamma", s, (k,), lambda: mp.polygamma(k, s)
    n = rng.randrange(-8, 9)
    yield "bessel_j", x, (n,), lambda: mp.besselj(n, x)
    yield "bessel_i", x, (n,), lambda: mp.besseli(n, x)
    yield "bessel_y", x, (n,), lambda: mp.bessely(n, x)
    yield "bessel_k", x, (n,), lambda: mp.besselk(n, x)
    yield "airy_ai", s, (), lambda: mp.airyai(s)
    yield "airy_bi", s, (), lambda: mp.airybi(s)
    z = (2 * rng.randrange(-256, 64) + 1) / 128
    order = rng.randrange(2, 11)
    yield "polylog", z, (order,), lambda: mp.polylog(order, z)


def check(cases, bits):
    count = 0
    for name, x, args, evaluate in cases:
        operation = getattr(Float(x, max(bits, 53)), name)
        try:
            expected = reference(evaluate, bits)
            for mode in RoundingMode:
                value = operation(*args, precision=bits, rounding=mode)
                if exact_result(value, bits) != expected[int(mode)]:
                    raise AssertionError(
                        f"{mode.name} got {value.to_exact_string()}, expected {expected[int(mode)]}"
                    )
                count += 1
        except Exception as exc:
            raise AssertionError(f"Float({x!r}).{name}{args} at {bits} bits") from exc
    return count


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=3927591)
    parser.add_argument("--precision", type=int, default=96, help="output precision in bits")
    parser.add_argument("--cases", type=int, default=12, help="random cases per function")
    options = parser.parse_args()
    if not 1 <= options.precision <= 16384 or options.cases < 0:
        parser.error("precision must be 1..16384 and cases must be nonnegative")
    print(f"mpmath={mp.__version__} seed={options.seed} precision={options.precision} "
          f"cases={options.cases}", flush=True)
    rng = random.Random(options.seed)
    total = check(fixed(), options.precision)
    for _ in range(options.cases):
        total += check(sample(rng), options.precision)
    print(f"Passed {total} special-function comparisons")


if __name__ == "__main__":
    main()
