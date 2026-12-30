#!/usr/bin/env python3
"""Check puremp against independent Python arithmetic. Run from any directory."""

import argparse
import decimal as dec
import math
import random
import struct
import subprocess
import sys
from fractions import Fraction
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BINARY = ("nearest", "zero", "positive", "negative", "away")
DECIMAL = (
    dec.ROUND_DOWN, dec.ROUND_UP, dec.ROUND_FLOOR, dec.ROUND_CEILING,
    dec.ROUND_HALF_UP, dec.ROUND_HALF_DOWN, dec.ROUND_HALF_EVEN,
)
TWO = Fraction(2)


def binary(x, precision, mode, *, sqrt=False, min_exponent=None):
    """Round a Fraction or its square root without using native floats."""
    if not x:
        return Fraction(0)
    negative = x < 0
    x = abs(x)
    top = x.numerator.bit_length() - x.denominator.bit_length()
    if x < TWO ** top:
        top -= 1
    if sqrt:
        top //= 2
    if min_exponent is not None:
        top = max(top, min_exponent)
    step = TWO ** (top + 1 - precision)
    if sqrt:
        scaled = x / (step * step)
        lower = math.isqrt(math.floor(scaled))
        exact = lower * lower == scaled
        halfway = Fraction(2 * lower + 1, 2) ** 2
    else:
        scaled = x / step
        lower = math.floor(scaled)
        exact = lower == scaled
        halfway = lower + Fraction(1, 2)
    if mode == "nearest":
        up = scaled > halfway or (scaled == halfway and lower % 2 == 1)
    else:
        up = mode == "away" or mode == ("negative" if negative else "positive")
    magnitude = (lower + int(up and not exact)) * step
    return -magnitude if negative else magnitude


def native_bits(x, width, mode="nearest"):
    """Apply subnormal spacing and finite limits before packing an exact value."""
    p, bias, code = (53, 1023, ">d") if width == 64 else (24, 127, ">f")
    y = binary(x, p, mode, min_exponent=1 - bias)
    largest = (2**p - 1) * 2 ** (bias + 1 - p)
    if abs(y) > largest:
        saturate = mode == "zero" or mode == ("positive" if x < 0 else "negative")
        magnitude = float(largest) if saturate else math.inf
    else:
        magnitude = float(abs(y))
    return int.from_bytes(struct.pack(code, -magnitude if x < 0 else magnitude), "big")


def reference_decimal(x, op, finish):
    """Bracket a Decimal result and require both neighbors to round alike."""
    for digits in (100, 200, 400):
        ctx = dec.Context(prec=digits)
        y = getattr(ctx, op)(x)
        if not ctx.flags[dec.Inexact]:
            return finish(y)
        lo, hi = finish(ctx.next_minus(y)), finish(ctx.next_plus(y))
        if lo == hi:
            return lo
    raise ArithmeticError(f"reference precision exhausted for {op}({x})")


def rounded_pair(label, exact, p, mode, *, sqrt=False):
    value = binary(exact, p, mode, sqrt=sqrt)
    diff = (value * value if sqrt else value) - exact
    return {label: value, label + "_direction": int(diff > 0) - int(diff < 0)}


def integer_row(a, b):
    q = abs(a) // abs(b) * (-1 if (a < 0) != (b < 0) else 1)
    return f"int {a} {b}", {
        "add": a + b, "sub": a - b, "mul": a * b,
        "trunc": q, "rem": a - q * b, "gcd": math.gcd(a, b),
    }


def binary_row(n, e, m, f, p, mode):
    a, b = n * TWO**e, m * TWO**f
    return f"binary {n} {e} {m} {f} {p} {mode}", {
        **rounded_pair("add", a + b, p, mode),
        **rounded_pair("sub", a - b, p, mode),
        **rounded_pair("mul", a * b, p, mode),
        **rounded_pair("div", a / b, p, mode),
        **rounded_pair("sqrt", abs(a), p, mode, sqrt=True),
        "sqrt_ratio": binary(abs(a / b), p, mode, sqrt=True),
        "f64": native_bits(a, 64, mode),
        "f32": native_bits(a, 32, mode),
    }


def decimal_row(a, b, p, mode, target):
    # Strings keep the input scale through conversion. A wide context supplies
    # the exact division to quantize when the quotient terminates. Otherwise
    # require the interval around its last digit to quantize identically.
    a, b = dec.Decimal(a), dec.Decimal(b)
    ctx = dec.Context(prec=p, rounding=mode)
    quotient = ctx.divide(a, b)
    inexact = int(ctx.flags[dec.Inexact])
    wide = dec.Context(prec=512, rounding=mode)
    unit = dec.Decimal(f"1e{target}")
    ratio = wide.divide(a, b)
    fixed = wide.quantize(ratio, unit)
    if Fraction(ratio) * Fraction(b) != Fraction(a):
        if wide.quantize(wide.next_minus(ratio), unit) != wide.quantize(wide.next_plus(ratio), unit):
            raise ArithmeticError(f"ambiguous fixed-point reference for {a}/{b}")
    return f"decimal {a} {b} {p} {mode} {target}", {
        "add": ctx.add(a, b), "mul": ctx.multiply(a, b),
        "div": quotient, "inexact": inexact,
        "div_quantized": fixed, "exponent": target,
        "sqrt": reference_decimal(a.copy_abs(), "sqrt", ctx.plus),
        "f64": native_bits(Fraction(a), 64),
    }


def trans_row(n, e, p, mode):
    # Bounded dyadic inputs have exact decimal representations at this precision.
    x = dec.Context(prec=len(str(abs(n))) - e).divide(dec.Decimal(n), dec.Decimal(1 << -e))

    def finish(y):
        return binary(Fraction(y), p, mode)

    return f"trans {n} {e} {p} {mode}", {
        "exp": reference_decimal(x, "exp", finish),
        "ln_abs": reference_decimal(x.copy_abs(), "ln", finish),
    }


def native_row(bits):
    x = struct.unpack(">d", bits.to_bytes(8, "big"))[0]
    exact = Fraction.from_float(x)
    return f"native {bits}", {
        "trunc": int(x), "rational": exact, "decimal": exact, "bits": bits,
    }


def corpus(seed, count):
    rng = random.Random(seed)

    def signed(bits):
        return (rng.getrandbits(bits) or 1) * rng.choice((-1, 1))

    # Always test ties, subnormal endpoints, overflow and distant operands.
    for bits in (0, 1 << 63, 1, (1 << 52) - 1, 1 << 52, 0x7FEFFFFFFFFFFFFF):
        yield native_row(bits)
    for mode in BINARY:
        for n, e in ((1, -1075), (-3, -150), ((1 << 54) - 1, 970),
                     (1, 1024), ((1 << 53) + 1, -53), (1, 0)):
            yield binary_row(n, e, -1, 0, 53, mode)
        yield trans_row(1, 0, 53, mode)
        for side in (-1, 1):
            yield trans_row((1 << 128) + side, -128, 24, mode)
            yield trans_row((1 << 128) + side * 123456789, -128, 24, mode)
    for mode in DECIMAL:
        yield decimal_row("6.25", "-2", 1, mode, -2)
        yield decimal_row("12451", "10000", 4, mode, -2)

    # Cross the 12-limb quotient optimization and the 4096-bit scratch
    # boundary with odd significands. Keep the seeded random stream intact.
    wide = random.Random(0xD1A1DE)
    for bits in (704, 705, 768, 4095, 4096, 4097):
        top = 1 << (bits - 1)
        a = -(top | wide.getrandbits(bits - 1) | 1)
        b = top | wide.getrandbits(bits - 1) | 1
        for mode in BINARY:
            yield binary_row(a, -bits, b, -bits, bits, mode)
        for delta in (-1, 0, 1):
            yield integer_row(a * b + delta, b)

    for i in range(count):
        mode = BINARY[i % len(BINARY)]
        p = rng.choice((1, 2, 24, 53, 64, 113, 256, rng.randint(2, 256)))
        a, b = signed(rng.randint(1, 2048)), signed(rng.randint(1, 2048))
        yield integer_row(a, b)
        x, y = Fraction(a, b), Fraction(signed(160), signed(160))
        yield f"rational {x} {y} {p} {mode}", {
            "add": x + y, "sub": x - y, "mul": x * y, "div": x / y,
            "f64": native_bits(x, 64), "f32": native_bits(x, 32),
            "from_rational": binary(x, p, mode),
        }
        yield binary_row(signed(rng.randint(1, 384)), rng.randint(-1200, 1050),
                         signed(rng.randint(1, 384)), rng.randint(-1200, 1050), p, mode)
        yield native_row(rng.getrandbits(1) << 63 | rng.randrange(0x7FF0000000000000))
        yield decimal_row(f"{signed(192)}e{rng.randint(-120, 120)}",
                          f"{signed(128)}e{rng.randint(-120, 120)}",
                          rng.randint(1, 70), DECIMAL[i % len(DECIMAL)], rng.randint(-75, 75))
        yield trans_row(signed(26), -24, p, mode)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=lambda s: int(s, 0), default=0x50555245)
    parser.add_argument("--cases", type=int, default=250, help="random cases per family")
    parser.add_argument("--runner", type=Path, help="prebuilt differential executable")
    args = parser.parse_args()
    if args.cases < 0:
        parser.error("--cases must be nonnegative")

    command = [str(args.runner.resolve())] if args.runner else [
        "cargo", "run", "--quiet", "--release", "--no-default-features",
        "--features", "std,decimal,float", "--example", "differential",
    ]
    print(f"seed={args.seed} cases={args.cases}", flush=True)
    rows = list(corpus(args.seed, args.cases))
    data = "".join(line + "\n" for line, _ in rows)
    result = subprocess.run(command, cwd=ROOT, input=data, stdout=subprocess.PIPE, text=True)
    output = result.stdout.splitlines()
    if result.returncode or len(output) != len(rows):
        if len(output) < len(rows):
            print(f"First missing input: {rows[len(output)][0]}", file=sys.stderr)
        sys.exit(f"runner exited {result.returncode}, received {len(output)}/{len(rows)} rows")

    checks = 0
    for (line, fields), actual in zip(rows, output):
        values = actual.split()
        if len(values) != len(fields):
            sys.exit(f"unexpected field count for {line}\n{actual}")
        for (label, expected), value in zip(fields.items(), values):
            if Fraction(value) != expected:
                sys.exit(f"{label} mismatch\ninput: {line}\nexpected: {expected}\nactual: {value}")
            checks += 1
    print(f"Passed {checks} comparisons across {len(rows)} rows")


if __name__ == "__main__":
    main()
