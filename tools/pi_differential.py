#!/usr/bin/env python3
"""Check certified constants, rational errors and digits of pi against mpmath."""

from fractions import Fraction

from differential import BINARY, binary
from special_differential import exact_result, reference

import mpmath as mp
from puremp import Float, RoundingMode, __version__, best_pi, best_rational


CONSTANTS = {
    "pi": lambda: +mp.pi,
    "pi_machin": lambda: +mp.pi,
    "pi_chudnovsky": lambda: +mp.pi,
    "tau": lambda: 2 * mp.pi,
    "sqrt_pi": lambda: mp.sqrt(mp.pi),
    "inv_pi": lambda: 1 / mp.pi,
    "golden_ratio": lambda: +mp.phi,
    "apery": lambda: mp.zeta(3),
    "glaisher": lambda: +mp.glaisher,
    "khinchin": lambda: +mp.khinchin,
    "e": lambda: +mp.e,
    "ln2": lambda: mp.log(2),
    "euler_gamma": lambda: +mp.euler,
    "catalan": lambda: +mp.catalan,
}
BITS = (1, 2, 7, 53, 64, 113, 256, 512, 1024)
LIMITS = (1, 7, 112, 113, 314, 16603, 16604, 2**128 - 1)
PLACES = (0, 1, 6, 24, 113, 314, 1000)
BLOCKS = ((0, 0), (0, 24), (12, 6), (31, 25), (314, 32), (1000, 73), (4096, 40))


def equal(label, got, expected):
    if got != expected:
        raise AssertionError(f"{label} got {got}, expected {expected}")


def endpoints(name, bits):
    # The shared helper requires agreement at two mpmath working precisions.
    rounded, _, _ = reference(CONSTANTS[name], bits)
    return rounded[BINARY.index("negative")], rounded[BINARY.index("positive")]


def fraction(x):
    return Fraction(*x.as_integer_ratio())


def check_constant(name):
    lo, hi = endpoints(name, max(BITS) + 80)
    for bits in BITS:
        for mode, direction in zip(RoundingMode, BINARY, strict=True):
            label = f"{name}({bits}, {direction})"
            expected = binary(lo, bits, direction)
            equal(f"reference {label}", binary(hi, bits, direction), expected)
            got = getattr(Float, name)(bits, mode)
            equal(label, exact_result(got, bits), expected)

    for limit in LIMITS:
        label = f"best_rational({name}, {limit})"
        expected = lo.limit_denominator(limit)
        equal(f"reference {label}", hi.limit_denominator(limit), expected)
        value, lower, upper = map(fraction, best_rational(name, limit))
        equal(label, value, expected)
        if not lower <= lo - value <= hi - value <= upper or lower <= 0 <= upper:
            raise AssertionError(f"{label} invalid signed error bounds [{lower}, {upper}]")
        if name == "pi":
            equal(f"best_pi({limit})", fraction(best_pi(limit)), expected)


def check_digits():
    end = max(max(PLACES), max(offset + count for offset, count in BLOCKS))
    lo, hi = endpoints("pi", 4 * end + 80)
    for radix, spec, method in [(10, "d", Float.pi_digits), (16, "x", Float.pi_hex_digits)]:
        places = max(PLACES) if radix == 10 else end
        scale = radix**places
        prefix = int(lo * scale)
        equal(f"base {radix} reference", int(hi * scale), prefix)
        digits = format(prefix, spec)
        for n in PLACES:
            text = digits[0] + ("." + digits[1:n + 1] if n else "")
            equal(f"{method.__name__}({n})", method(n), text)
        if radix == 16:
            for offset, count in BLOCKS:
                equal(f"pi_hex_block({offset}, {count})", Float.pi_hex_block(offset, count),
                      digits[1 + offset:1 + offset + count])


def main():
    print(f"puremp {__version__}, mpmath {mp.__version__}")
    for name in CONSTANTS:
        check_constant(name)
    check_digits()
    print(f"Passed {len(CONSTANTS) * len(BITS) * len(BINARY)} rounded constants, "
          f"{len(CONSTANTS) * len(LIMITS)} rational approximations with signed errors, "
          f"{len(LIMITS)} best_pi cases and {2 * len(PLACES) + len(BLOCKS)} digit strings")


if __name__ == "__main__":
    main()
