#!/usr/bin/env python3
"""Independent mpmath checks for the complex analytic and character APIs.

The default runs the fixed cases plus one small randomized batch. For a longer
run, use e.g. --seed 925 --cases 10000 --jobs 8. A reported random case k
is reproducible with the same seed, --start k --cases 1 --random-only.
"""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from fractions import Fraction
from functools import lru_cache
import json
import os
from math import comb, factorial, gcd, isqrt, lcm
from pathlib import Path
import random
import subprocess
import tempfile
import time

from differential import BINARY, TWO, binary

try:
    import mpmath as mp
except ImportError as exc:
    raise SystemExit("Install mpmath in the development environment for this check") from exc

ROOT = Path(__file__).resolve().parents[1]
FAMILIES = ("zeta", "hurwitz", "psi", "critical", "alternating", "l", "sums")
# Full periods for primitive characters. Every nonprincipal power used
# here stays primitive, including all nontrivial powers at prime moduli.
BASES = {
    1: (0,),
    3: (-1, 0, 1),
    4: (-1, 0, -1, 1),
    5: (-1, 0, 1, 3, 2),
    7: (-1, 0, 2, 1, 4, 5, 3),
    8: (-1, 0, -1, 1, -1, 1, -1, 0),
    11: (-1, 0, 1, 8, 2, 4, 9, 7, 3, 6, 5),
    13: (-1, 0, 1, 4, 2, 9, 5, 11, 3, 8, 10, 7, 6),
}


def character(f, multiple=1, power=1, other=2, frequency=1):
    table = BASES[f]
    return (f * multiple, max(table) + 1, power, other, frequency, *table)


GRAM_LAST = 3_068_616_521
# Floor of 2^224 times the positive stationary height of theta.
# Integer shifts keep the sampled dyadics independent of mpmath.
THETA_MIN_224 = 169573642804167605903082474073666848457697030963209431594450223927720


# Floors of 2^144 times g_0, Im zetazero(127), and the root of Z'
# near -282.81408, respectively. Each pair of neighbors exercises
# cancellation in one of theta, Hardy Z and its first derivative.
CRITICAL_144 = (
    397970168265717799398607505110209713961979871,
    6299182551849136959859394389560400681584993702,
    -6306964815039776442809889871406355116973653087,
)


# Family, output precision, binary shift, real numerator, imaginary
# numerator, then optional offset, index, derivative order or character data.
# Prepend new cases to preserve the existing negative indices.
FIXED = (
    ("zeta", 103, 144, 1 << 143, CRITICAL_144[1]),
    ("zeta", 109, 116, -2 << 116, 1),
    ("l", 89, 76, -1 << 76, -1, *character(5)),
    ("l", 103, 85, 1, 1, *character(5, 1, 2)),
    ("l", 91, 70, 0, 1, *character(1, 30)),
    ("hurwitz", 103, 1, 1, -128, 7, 6),
    ("hurwitz", 107, 2, 1, 4095, 8, 1),
    ("hurwitz", 139, 0, 1, -1024, 37, 5),
    ("quadratic", 101, 0, 0, 0, 5),
    ("alternating", 117, 0, 1, 0),
    ("alternating", 107, 0, 70, 0),
    ("alternating", 107, 0, 257, 0),
    ("alternating", 103, 180, 1 << 180, 1),
    ("quadratic", 103, 160, 0, 1, -4),
    ("quadratic", 103, 160, 1, 1, -4),
    ("quadratic", 103, 160, 1 << 160, 1, 5),
    ("quadratic", 109, 1, 1, 0, 8),
    ("zeta", 117, 180, 1, 3),
    ("zeta", 111, 201, 1 << 201, -1),
    ("zeta", 113, 201, 1 << 200, 1),
    ("critical", 101, 1, 1, 0),
    ("periodic", 114, 0, 1, 0, 1, 1, 3, -1, -1, 3),
    ("periodic", 113, 0, 1, 0, 1, 1, 3, 2, -1, 5),
    ("periodic", 104, 92, 1 << 92, 3, 3, 0, 1),
    ("periodic", 95, 125, (1 << 125)+3, 3, 1, 1, 3),
    ("periodic", 87, 1, 1, 2048, 1, 0, 1, 0, -1, 1, 2, 5, 7),
    ("periodic", 71, 0, -12, 0, 1, -1, 3, 2, 3, 5, 0, 0, 1, 3, -2, 17),
    ("l", 97, 0, -2, 0, *character(1)),
    ("l", 97, 0, -3, 0, *character(5, 2)),
    ("l", 97, 0, 0, 0, *character(1, 30)),
    ("l", 97, 0, 0, 0, *character(5, 11)),
    ("l", 97, 1, 1, 0, *character(3)),
    ("l", 97, 128, 0, 1, *character(1, 6)),
    ("l", 97, 128, 1 << 128, 1, *character(1, 4)),
    ("gamma", 1, 384, 1, 1),
    ("gamma", 128, 512, 1, -1),
    ("finite", 113, 2, 1, 0, 1, 5, *([0]*29), -2),
    ("finite", 83, 1, 1, 0, 0, 3, 0, 0, 0, 0, 0, -2),
    ("finite", 96, 0, 1, 0, 9, 1, 0, -1),
    ("finite", 96, 0, 0, 0, 1, -1, -1, 0, 0, 1),
    *(("critical", 113, 144, 1 << 143, k+j) for k in CRITICAL_144 for j in (0, 1)),
    ("gram", 1, 0, 0, 0, -1),
    ("gram", 113, 224, 0, THETA_MIN_224, 0),
    ("gram", 161, 224, 0, -THETA_MIN_224-1, 667),
    ("gram", 257, 0, 0, 1 << 30, GRAM_LAST),
    ("zeta", 1, 0, 0, 0),
    ("zeta", 71, 0, 1, 0),
    ("zeta", 101, 63, 2**63, 1),
    ("zeta", 135, 50, 2**50 - 1, 0),
    ("hurwitz", 87, 0, -8, 0, 1, 2),
    ("hurwitz", 69, 0, 1, 0, 1, 3),
    ("hurwitz", 127, 58, 2**58 + 1, -1, 5, 7),
    ("psi", 101, 94, -(3 << 94), 1, 5),
    ("psi", 137, 4, 21, -17, 36),
    ("critical", 113, 3, 4, 113),
    ("critical", 113, 3, 4, 114),
    ("critical", 109, 1, 1, 2048),
    ("alternating", 67, 0, 1, 0),
    ("alternating", 127, 68, 2**68, -1),
    ("alternating", 89, 0, -7, 0),
    ("l", 85, 0, 0, 0, *character(1, 6)),
    ("l", 113, 0, 0, 0, *character(3, 3)),
    ("l", 1, 0, 1, 0, *character(4, 2)),
    ("l", 53, 0, 0, 0, 32, 8, 1, 1, 1,
     -1, 0, -1, 1, -1, 7, -1, 2, -1, 2, -1, 7, -1, 1, -1, 0,
     -1, 4, -1, 5, -1, 3, -1, 6, -1, 6, -1, 3, -1, 5, -1, 4),
    ("psi", 113, 10, 512, -24652, 3),
    ("psi", 384, 1, -13, 0, 64),
    ("psi", 64, 1, -15, -1, 64),
    ("psi", 128, 4, -120, -14, 64),
    ("stieltjes", 73, 0, 0, 0, 1, 3, 4),
    ("l", 81, 0, 1, 0, *character(5)),
    ("l", 115, 2, -13, 3, *character(5, 2)),
    ("l", 113, 1, 1, 13, *character(8)),
    ("sums", 3, 0, 0, 0, *character(7, 3, 4, 2, -21)),
    ("sums", 139, 0, 0, 0, *character(13, 2, 5, 8, -19)),
    ("gamma", 103, 384, 0, 1),
    ("gamma", 111, 384, 1 << 384, -1),
    ("gamma", 95, 384, -(2 << 384), -1),
    ("l", 115, 99, 1 << 99, 1, *character(1, 6)),
    ("zeta", 113, 192, 0, 1),
    ("zeta", 89, 384, -1, 1 << 192),
    ("zeta", 97, 190, 1, 1),
    ("quadratic", 119, 0, 1, 0, -4),
    ("quadratic", 113, 0, 1, 0, 5),
    ("quadratic", 1, 0, 0, 0, -3),
    ("quadratic", 91, 0, -2, 0, 8),
    ("quadratic", 107, 1, 1, 26, -15),
    ("quadratic", 127, 2, -5, 3, 24),
    ("quadratic", 97, 60, 1 << 60, 1, -7),
    ("quadratic", 83, 32, (1 << 32) + 1, -1, 13),
    ("quadratic", 41, 96, 0, -1, 5),
    ("quadratic", 53, 96, 1 << 96, 1, -4),
    ("l", 101, 1, 1, 2048, *character(5, 1, 2)),
    ("zeta", 113, 2, -81, -4096),
    ("hurwitz", 83, 1, 1, -2048, 1, 3),
    ("high_gamma", 191, 1, 1, 1 << 31, 2433292321),
    ("high_gamma", 99, 1, -2001, -16384, 31579),
    ("finite", 7, 0, 0, 0),
    ("finite", 127, 0, -256, 0, -(3**256), 0, 1),
    ("finite", 113, 0, 113, 0, 1, 1),
    ("finite", 71, 0, 3, 0, 1, 0, -27),
    ("finite", 103, 1, 1, 0, 0, 1, 0, 0, 0, 0, 0, -2),
    ("finite", 3, 2, 3, 0, 1, *([0]*14), 1),
    ("finite", 79, 3, -5, 0, 32, *([0]*254), -1),
    ("finite", 53, 4, 1, 0, -1, *([0]*65534), 2),
    ("finite", 101, 1, 1, -2048, *(range(-32, 33))),
    ("finite", 81, 80, 0, 1, 1, -2, 0, 1),
)


def generated(seed, index, override=None):
    rng = random.Random(f"{seed}/{index}")
    family = rng.choice(FAMILIES)
    if override:
        family = override
    p = rng.choice((1, 7, 17, 32, 53, 64, 85, 113, 128, 191, 256, 384))
    if family == "periodic":
        n = rng.choice((1, 2, 3, 4, 5, 7, 11, 16))
        kind = rng.randrange(10)
        shape = rng.randrange(5)
        terms = [(rng.randint(-23, 23) if shape != 1 else 0,
                  rng.randint(-23, 23) if shape != 2 else 0,
                  rng.randint(1, 23)) for _ in range(n)]
        if kind == 0:
            shift, x, y = 0, 1, 0
            terms = terms[:2]
        elif kind == 1:
            shift, x, y = 0, -rng.randrange(18), 0
        elif kind < 5:
            shift = rng.choice((16, 56, 89, 125))
            x, y = (1 << shift) + rng.randint(-1, 1), rng.choice((-3, -1, 1, 3))
        else:
            shift = rng.randint(1, 7)
            x = rng.randint(-80, 80)
            y = 0 if kind == 5 else rng.randint(-120, 120)
        if shape == 0:
            terms.extend([(-a, -b, d) for a, b, d in terms])
        elif shape == 3:
            terms *= 2
        return (family, p, shift, x, y, *(a for triple in terms for a in triple))
    if family == "gram":
        n = rng.choice((rng.randint(-1, 12), rng.randint(0, 1024),
                        rng.randint(0, 1 << rng.randint(10, 31)),
                        rng.randint(-1, GRAM_LAST), GRAM_LAST-rng.randrange(32)))
        shift = rng.choice((0, 1, 8, 17, 48, 96, 128, 191, 224))
        kind = rng.randrange(6)
        if kind == 0:
            # Consecutive dyadics straddling the stationary point.
            y = (THETA_MIN_224 >> (224-shift)) + rng.randrange(2)
        elif kind == 1:
            shift = rng.choice((64, 192, 512, 12000, 65000))
            y = rng.choice((1, 3, 5))
        elif kind == 2:
            y = (1 << (30+shift))-rng.randint(0, 8)
        elif kind == 3:
            y = rng.randint(0, 32 << shift)
        else:
            y = rng.randint(0, 1 << (rng.randint(5, 30)+shift))
        return (family, p, shift, 0, rng.choice((-y, y)), n)
    if family == "sparse":
        # Keep only populated indices in the parent process, even for
        # large batches. Include powers, primes and semiprimes as leaves.
        n = rng.choice((256, 257, 529, 729, 1024, 1313, 2310, 4093,
                        4096, 8192, 16384, 65536))
        count = rng.randint(1, min(n//64, 16))
        indices = [*rng.sample(range(2, n), count-1), n]
        terms = {j: rng.choice((-1, 1))*rng.randint(1, 1000) for j in indices}
        if rng.randrange(2):
            terms[1] = rng.randint(-1000, 1000)
        kind = rng.randrange(6)
        if kind == 0:
            shift, x, y = 0, rng.randint(-4, 6), 0
        elif kind == 1:
            shift, x, y = 3, rng.randint(-21, 26), 0
        elif kind == 2:
            shift, x, y = 1, 1, rng.choice((-2048, 2048, -1, 6))
        elif kind == 3:
            # Remove the constant at s=0 to expose the tiny correction.
            terms[1] = -sum(a for j, a in terms.items() if j > 1)
            shift = rng.choice((32, 64, 128, 192, 384))
            x, y = rng.randint(-3, 3), rng.choice((-1, 1))
        else:
            shift, x, y = 3, rng.randint(-37, 37), rng.randint(-512, 512)
        return (family, p, shift, x, y, terms)
    if family == "finite":
        n = rng.choice((0, 1, 3, 7, 16, 31, 48, 96, 127, 257))
        a = [rng.randint(-1000, 1000) for _ in range(n)]
        kind = rng.randrange(8)
        if kind == 0:
            return (family, p, 0, rng.randint(-24, 24), 0, *a)
        if kind == 1:
            # Exact cancellation of integer powers, including an
            # arbitrary-precision coefficient at a large prime index.
            k = rng.randint(1, 47)
            j = rng.choice((2, 3, 9, 11, 31, 67))
            c = rng.getrandbits(400)+1
            return (family, p, 0, k, 0, c, *([0]*(j-2)), -c*j**k)
        if kind == 2:
            # Cancel equal radical parts at k/d, then retain a
            # rational constant, sometimes exactly zero.
            shift = rng.randint(1, 3)
            d = 1 << shift
            k = rng.choice((-5, -3, -1, 1, 3, 5))
            j = rng.randint(2, 5)
            a = [0]*(j*2**d)
            a[0] = rng.choice((0, 0, 1, -1, rng.getrandbits(260)))
            c = rng.randint(-999, 999)
            a[j-1] = c << max(0, -k)
            a[-1] = -c << max(0, k)
            return (family, p, shift, k, 0, *a)
        if kind == 3:
            # The exact value is the midpoint 1 + 2^(-p).
            p = rng.randint(1, 256)
            return (family, p, 0, p, 0, 1, 1)
        if kind == 4:
            return (family, p, 3, rng.randint(-65, 65), 0, *a)
        if kind == 5:
            return (family, p, 1, 1, rng.choice((-2048, 2048)), *a)
        if kind == 6:
            a = [c if rng.randrange(8) == 0 else 0 for c in a]
        shift = rng.randint(1, 9)
        real = rng.randint(-16, 16) << shift if kind == 6 else rng.randint(-128, 128)
        return (family, p, shift, real, rng.randint(-1024, 1024), *a)
    if family == "high_hurwitz":
        # Sample both sides of the transition to integer progressions.
        shift = rng.randint(1, 10)
        unit = 1 << shift
        a = rng.choice((unit//2, 0, unit, rng.randint(-28*unit, 12*unit)))
        b = rng.choice((-1, 1))*rng.choice((
            64*unit-1, 64*unit, 1024*unit, rng.randint(64*unit, 1024*unit)))
        q = rng.randint(1, 7)
        r = rng.choice((1, 8*q-1, 8*q+1, rng.randint(1, 8*q)))
        return ("hurwitz", p, shift, a, b, r, q)
    if family == "heights":
        shift = rng.randint(1, 10)
        unit = 1 << shift
        a = rng.choice((unit//2, unit//2, 0, unit, rng.randint(-28*unit, 12*unit)))
        b = rng.choice((-1, 1))*rng.choice((
            1024*unit, 1024*unit-1, rng.randint(64*unit, 1024*unit),
            rng.randint(256*unit, 1024*unit)))
        family = rng.choice(("gamma", "critical", "zeta", "hurwitz", "l", "l"))
        args = ()
        if family == "critical":
            a = unit//2
        elif family == "l":
            f = rng.choice(tuple(BASES))
            k = rng.randint(1, max(max(BASES[f]), 1))
            args = character(f, rng.choice((1, 1, 1, 2)), k)
        elif family == "hurwitz":
            args = rng.choice(((1, 2), (1, 3), (4, 5), (9, 7), (37, 11)))
        return (family, p, shift, a, b, *args)
    if family == "high_gamma":
        shift = rng.randint(1, 12)
        unit = 1 << shift
        a = rng.choice((unit//2, -1024*unit, rng.randint(-1024*unit, 1024*unit),
                        rng.randint(1, 1 << (30+shift))))
        height = rng.randint(6, 30)
        b = rng.choice((-1, 1)) * rng.randint(1 << (height-1+shift), 1 << (height+shift))
        # Choose a common scale, keeping the exact dyadic result small
        # enough for decimal fraction output at all supported heights.
        with mp.workprec(80):
            scale = -int(mp.re(mp.loggamma(mp.mpc(a, b)/unit))/mp.log(2))
        return (family, p, shift, a, b, scale)
    if family == "gamma":
        shift = rng.choice((5, 6, 17, 34, 71, 191, 384, 512))
        unit = 1 << shift
        x = rng.choice((-2, -1, 0, 1, 2, rng.randint(-128, 128))) * unit
        x += rng.choice((0, 0, 0, unit//2, -1, 1))
        return (family, p, shift, x, rng.choice((-3, -1, 1, 3)))
    if family == "origin":
        shift = rng.choice((17, 34, 58, 90, 128, 192, 256))
        t = 1 << shift
        x = rng.choice((0, 1, -1, 2, -2, t, -t))
        y = rng.choice((-3, -1, 1, 3)) * t
        return ("zeta", p, 2*shift, x, y)
    if family == "log_derivatives":
        shift = rng.choice((6, 17, 34, 58, 90, 128))
        unit = 1 << shift
        x = rng.choice((0, 0, 1, 1, -1, -2, -3, -4, -5, -8))*unit
        x += rng.choice((-1, 0, 0, 1))
        y = rng.choice((-3, -1, 1, 3))
        f = rng.choice((1, 1, 3, 4, 5, 7, 8))
        if f == 1 and rng.randrange(2):
            return ("zeta", p, shift, x, y)
        multiple = rng.choice((1, 2, 3, 6, 30) if f == 1 else (1, 1, 2, 3))
        k = rng.randint(1, max(max(BASES[f]), 1))
        return ("l", p, shift, x, y, *character(f, multiple, k))
    if family == "poles":
        shift = rng.choice((6, 17, 34, 58, 90, 128))
        unit = 1 << shift
        x = rng.choice((0, unit, unit, unit-1, unit+1))
        q = rng.choice((1, 2, 3, 4, 6, 8, 9, 10, 12))
        return ("l", p, shift, x, rng.choice((-1, 1)), *character(1, q))
    if family == "stieltjes":
        a, b = rng.choice(((1, 1), (1, 3), (1, 4), (3, 2), (5, 7), (9, 4),
                           (rng.randint(1, 13), rng.randint(1, 13))))
        order = rng.choice((0, 1, 2, 3, 4, 5, 8, 12, 16, 24, 32, 64, 127, 128, 255, 256))
        return (family, p, 0, 0, 0, a, b, order)
    shift = rng.randint(1, 12)
    unit = 1 << shift
    a, b = rng.randint(-8*unit, 12*unit), rng.randint(-25*unit, 25*unit)
    choice = rng.randrange(8)
    if choice == 0:
        b = 0
    elif choice == 1:
        a, b = rng.randint(-9, 8)*unit, 0
    elif choice == 2:
        shift = rng.choice((17, 34, 58, 90))
        unit = 1 << shift
        a, b = unit + rng.randint(-1, 1), rng.choice((-1, 1))
    elif choice == 3:
        a = unit // 2
    args = ()
    if family == "quadratic":
        d = rng.choice((-3, -4, -7, -8, -11, -15, -19, -20, -23, -24, -31, -35, -39,
                        -40, -43, -47, -51, -52, -56, -59, -67, -163, 5, 8, 12, 13,
                        17, 21, 24, 28, 29, 33, 37, 40, 41, 44, 53, 56, 60, 61, 65))
        if choice == 4:
            a = b = 0
        elif choice == 5:
            a, b = unit // 2, rng.randint(-64*unit, 64*unit)
        elif choice == 6:
            a, b = -rng.randint(1, 12)*unit, 0
        elif choice == 7:
            if rng.randrange(3) == 0:
                a, b = unit, 0
            else:
                shift = rng.choice((96, 128, 160))
                unit = 1 << shift
                a, b = rng.choice((0, unit)), rng.choice((-3, -1, 1, 3))
                d = rng.choice((-3, -4, -7, -8, 5, 8, 12, 13))
        if a == unit and b == 0:
            # Laurent data require an independent generalized
            # Stieltjes evaluation for every unit of the period.
            d = rng.choice((-3, -4, -7, -8, 5, 8, 12, 13))
            shift, a = 0, 1
        args = (d,)
    elif family == "critical":
        a = unit // 2
        if choice == 0:
            b = rng.randint(-1024*unit, 1024*unit)
    elif family == "psi":
        if b == 0 and a <= 0 and a % unit == 0:
            b = 1
        args = (rng.choice((1, 2, 3, 5, 8, 17, 33, 64)),)
    elif family == "hurwitz":
        args = (rng.randint(1, 27), rng.randint(1, 29))
    elif family in ("sums", "l"):
        f = rng.choice(tuple(BASES))
        k = rng.randint(1, max(max(BASES[f]), 1))
        args = character(f, rng.choice((1, 1, 1, 2, 3)), k, rng.randint(0, 24),
                         rng.choice((0, rng.randint(-100, 100), -(1 << 63))))
        if family == "sums":
            a = b = shift = 0
        elif f == 1 and a == unit and b == 0:
            b = 1
    return (family, p, shift, a, b, *args)


def divide(poly, monic):
    """Long division, with coefficients in ascending order."""
    r = list(poly)
    q = [0] * (len(r) - len(monic) + 1)
    terms = [(j, c) for j, c in enumerate(monic) if c]
    for i in reversed(range(len(q))):
        q[i] = r[i + len(monic) - 1]
        if q[i]:
            for j, c in terms:
                r[i+j] -= q[i]*c
    return q, r[:len(monic)-1]


@lru_cache(None)
def cyclotomic(n):
    poly = [-1] + [0]*(n-1) + [1]
    for d in range(1, n):
        if n % d == 0:
            poly, r = divide(poly, cyclotomic(d))
            if any(r):
                raise ArithmeticError("inexact cyclotomic division")
    return poly


def numeric(x):
    return mp.mpf(x.numerator) / x.denominator if isinstance(x, Fraction) else x


def components(z, real=False):
    if isinstance(z, Fraction):
        return z, Fraction()
    return mp.re(z), Fraction() if real else mp.im(z)


def roots(terms, order, scale=1):
    """Direct exponential sum with exact detection of rational coordinates.

    Reduce 2 Re(z) and 2 Im(z) modulo Φ_n over the rationals. This
    distinguishes true zeros and dyadic boundaries from numerical
    cancellation, independently of the Rust trace calculations.
    """
    n = lcm(order, 4)
    x, y = [0]*n, [0]*n
    value = mp.mpc(0)
    for j, c in terms:
        j = j*(n//order) % n
        value += numeric(c)*mp.expjpi(mp.mpf(2*j)/n)
        x[j] += c
        x[-j] += c
        y[(j-n//4) % n] += c
        y[(-j-n//4) % n] -= c
    out = []
    for poly, v in zip((x, y), components(value/mp.sqrt(scale))):
        _, r = divide(poly, cyclotomic(n))
        if not any(r):
            v = Fraction()
        elif isqrt(scale)**2 == scale:
            if not any(r[1:]):
                v = Fraction(r[0], 2*isqrt(scale))
        else:
            # Normalization introduces a square root. Reduce the
            # square and test both numerator and denominator exactly.
            square = [0]*n
            for j, a in enumerate(r):
                if a:
                    for k, b in enumerate(r):
                        square[(j+k) % n] += a*b
            _, squared = divide(square, cyclotomic(n))
            if not any(squared[1:]):
                c = Fraction(squared[0], 4*scale)
                root = Fraction(isqrt(c.numerator), isqrt(c.denominator))
                if root**2 == c:
                    v = -root if v < 0 else root
        out.append(v)
    return tuple(out)


def period(q, order, power, table):
    return [None if gcd(a, q) != 1 else (table[a % len(table)] * power) % order
            for a in range(q)]


def sums(args):
    q, order, k, j, frequency, *table = args
    chi = period(q, order, k, table)
    other = period(q, order, j, table)
    e = chi[frequency % q]
    jacobi = [(a+b, 1) for a, b in zip(chi, (other[(1-i) % q] for i in range(q)))
              if a is not None and b is not None]

    def gauss(values, u, normalized=False):
        h = len(values)
        n = lcm(4, order, h)
        phase = n//4 if normalized and values[-1] != 0 else 0
        terms = [(e*(n//order) + a*u*(n//h) - phase, 1)
                 for a, e in enumerate(values) if e is not None]
        return roots(terms, n, h if normalized else 1)

    primitive = period(len(table), order, k, table)
    return {
        "value": roots([] if e is None else [(e, 1)], order),
        "gauss": gauss(chi, 1),
        "frequency": gauss(chi, frequency),
        "jacobi": roots(jacobi, order),
        "root": (Fraction(1), Fraction()) if all(not e or 2*e == order for e in primitive)
                else gauss(primitive, 1, True),
    }


def negative_zeta(m, a):
    """ζ(−m,a) from an exact Bernoulli polynomial."""
    return -sum(comb(m+1, k)*Fraction(*mp.bernfrac(k))*a**(m+1-k)
                for k in range(m+2))/(m+1)


def periodic_reference(s, args):
    """Independent sum of Hurwitz values and slopes at exact offsets."""
    c = [(Fraction(a, d), Fraction(b, d)) for a, b, d in
         zip(args[::3], args[1::3], args[2::3], strict=True)]
    q = len(c)
    mean = tuple(sum(v)/q for v in zip(*c))
    residue = mp.mpc(*map(numeric, mean))
    log = mp.log(q)
    parts = []
    for j, (a, b) in enumerate(c, 1):
        t = mp.mpf(j)/q
        phase = mp.mpc(numeric(a), numeric(b))
        if s == 1:
            v = -mp.digamma(t)
            d = -mp.stieltjes(1, t)
            parts.append((phase*(v-log), phase*(d-log*v+log**2/2)))
        else:
            v = mp.zeta(s, t)
            d = mp.zeta(s, t, 1)
            parts.append((phase*v, phase*(d-log*v)))
    value, slope = (mp.fsum(v)/mp.power(q, s) for v in zip(*parts))
    def split(z):
        return tuple(x if mp.im(s) or any(column) else Fraction()
                     for x, column in zip(components(z), zip(*c)))
    out = {}
    if s != 1 or not any(mean):
        out.update(periodic=split(value), periodic_d=split(slope))
    if s != 1:
        value -= residue/(s-1)
        slope += residue/(s-1)**2
    out.update(regular=split(value), regular_d=split(slope))
    if not mp.im(s) and mp.re(s) <= 0 and mp.isint(s):
        n = -int(mp.re(s))
        weights = [q**n * negative_zeta(n, Fraction(j, q)) for j in range(1, q+1)]
        exact = tuple(sum(a*w for a, w in zip(column, weights)) for column in zip(*c))
        out["periodic"] = exact
        out["regular"] = tuple(a+r/(n+1) for a, r in zip(exact, mean))
    return out


def l_reference(s, args):
    q, order, k, _, _, *table = args
    chi = period(q, order, k, table)
    real = all(not e or 2*e == order for e in chi)
    parity = int(chi[-1] != 0)
    count = 0
    x = (s+parity)/2
    pole = not mp.im(x) and mp.re(x) <= 0 and mp.isint(x)
    slopes, values, seconds = [], [], []
    for j in range(1, q+1):
        e = chi[j % q]
        if e is None:
            continue
        phase = mp.expjpi(mp.mpf(2*e)/order)
        if 2*e % order == 0:
            phase = (-1)**(2*e//order)
        a = mp.mpf(j)/q
        if s == 1:
            v, d = -mp.digamma(a), -mp.stieltjes(1, a)
        else:
            v, d = mp.zeta(s, a), mp.zeta(s, a, 1)
        values.append(v*phase)
        slopes.append((d-mp.log(q)*v)*phase)
        if pole:
            seconds.append((mp.zeta(s, a, 2) - 2*mp.log(q)*d + mp.log(q)**2*v)*phase)
    value, slope = (mp.fsum(v)/mp.power(q, s) for v in (values, slopes))
    out = {"l": components(value, real and not mp.im(s)),
           "l_d": components(slope, real and not mp.im(s))}
    if mp.im(s) == 0 and mp.re(s) <= 0 and mp.isint(s):
        n = -int(mp.re(s))
        terms = [(chi[j % q], q**n*negative_zeta(n, Fraction(j, q)))
                 for j in range(1, q+1) if chi[j % q] is not None]
        out["l"] = roots(terms, order)
        if n == 0:
            count = sum(1 for t in range(2, q+1)
                        if q % t == 0 and gcd(t, len(table)) == 1
                        and all(t % d for d in range(2, isqrt(t)+1))
                        and (table[t % len(table)]*k) % order == 0)
            if count + int(len(table) > 1 and parity == 0) >= 2:
                out["l_d"] = components(Fraction())
                slope = 0
    if real and not mp.im(s):
        out["real_l_d"] = out["l_d"]
    if any(out["l"]):
        out["l_log_d"] = components(slope/value, real and not mp.im(s))
        if real and not mp.im(s):
            out["real_l_log_d"] = out["l_log_d"]
    if q == 1 and s == 0:
        return out
    if pole:
        # At a trivial zero multiply the Laurent expansion of gamma
        # directly by the Taylor expansion of the full-period L-series.
        n = -int(mp.re(x))
        residue = mp.mpf(2*(-1)**n)/factorial(n)*(mp.pi/q)**n
        second = mp.fsum(seconds)/mp.power(q, s)
        result = residue*slope
        derivative = residue*(second + (mp.log(q/mp.pi)+mp.digamma(n+1))*slope)/2
    else:
        factor = (q/mp.pi)**x*mp.gamma(x)
        result = factor*value
        derivative = factor*(slope + (mp.log(q/mp.pi)+mp.digamma(x))*value/2)
    if s == 0 and count >= 2 + int(len(table) == 1):
        derivative = Fraction()
    out["completed_d"] = components(derivative, real and not mp.im(s))
    if real and mp.re(s) == mp.mpf("0.5") and q == len(table):
        out["completed_d"] = Fraction(), out["completed_d"][1]
    exact_real = real and (not mp.im(s) or (mp.re(s) == mp.mpf("0.5") and q == len(table)))
    out["completed"] = components(result, exact_real)
    if s == 0 and parity == 1:
        out["completed"] = roots([(e, q*c) for e, c in terms], order, q)
    if s == 1 and len(table) == 4:
        # β(1) = π/4. With these multiples only 3 can remove an
        # additional Euler factor, multiplying the value by 4/3.
        out["completed"] = components(Fraction(q, 3 if q % 3 == 0 else 4))
    return out


@lru_cache(None)
def kronecker_period(d):
    """Compute (D/n) from prime factors and direct square tests."""
    def symbol(n):
        if gcd(d, n) != 1:
            return 0
        sign = 1
        for p in range(2, n+1):
            while n % p == 0:
                n //= p
                if p == 2:
                    square = d % 8 in (1, 7)
                else:
                    square = any((k*k-d) % p == 0 for k in range(1, p))
                if not square:
                    sign = -sign
        return sign

    values = tuple(symbol(n) for n in range(abs(d)))
    assert not sum(values) and values[-1] == (1 if d > 0 else -1)
    return values


def finite_integer(coefficients, k):
    return sum((a*Fraction(j)**(-k) for j, a in enumerate(coefficients, 1) if a),
               Fraction())


def finite_reference(row, s):
    _, _, shift, x, y, *coefficients = row
    active = [(j, a) for j, a in enumerate(coefficients, 1) if a]
    if y:
        value = mp.fsum(a*mp.power(j, -s) for j, a in active)
        slope = mp.fsum(-a*mp.log(j)*mp.power(j, -s) for j, a in active if j > 1)
        return {"finite": components(value), "finite_d": components(slope)}
    exponent = Fraction(x, 1 << shift)
    k, d = exponent.numerator, exponent.denominator
    if d == 1:
        value = finite_integer(coefficients, k)
    else:
        # Factor each populated index directly, keeping rational weights
        # exact. This separates zeros and midpoints from close values.
        groups = Counter()
        for j, a in active:
            weight = Fraction(a)
            if d < j.bit_length():
                m = 2
                while m**d <= j:
                    while j % (m**d) == 0:
                        j //= m**d
                        weight *= Fraction(m)**(-k)
                    m += 1
            groups[j] += weight
        parts = [(j, a) for j, a in groups.items() if j > 1 and a]
        value = groups.get(1, Fraction())
        if parts:
            value = numeric(value)+mp.fsum(numeric(a)*mp.power(j, -s) for j, a in parts)
    # Group the derivative's exact rational weights by radical and log.
    # This detects zero instead of rounding a residual from log(p**k).
    logs = Counter()
    for j, a in active:
        factors = []
        r = m = 1
        p = 2
        while j > 1:
            if p*p > j:
                p = j
            e = 0
            while j % p == 0:
                e += 1
                j //= p
            if e:
                factors.append((p, e))
                r *= p**(e % d)
                m *= p**(e // d)
            p += 1
        for p, e in factors:
            logs[r, p] -= a*e*Fraction(m)**(-k)
    slope = mp.fsum(numeric(a)*mp.log(p)*mp.power(r, -s)
                    for (r, p), a in logs.items() if a)
    return {"finite": components(value, True), "real_finite": components(value, True),
            "finite_d": components(slope, True), "real_finite_d": components(slope, True)}


def quadratic_reference(s, d):
    q = abs(d)
    chi = kronecker_period(d)
    units = [(j, c) for j, c in enumerate(chi) if c]
    # Give mpmath high-precision offsets to avoid its nested full-period
    # reflection sum at every rational shift in the left half-plane.
    offsets = [(mp.mpf(j)/q, c) for j, c in units]
    real = not mp.im(s)
    negative = real and s <= 0 and mp.isint(s)

    def special(n):
        return q**n*sum(c*negative_zeta(n, Fraction(j, q)) for j, c in units)

    def hurwitz(t, order=0):
        return mp.fsum(c*mp.zeta(t, a, derivative=order) for a, c in offsets)/mp.power(q, t)

    out = {}
    if s == 1 or (s == 0 and d > 0):
        residue = -mp.fsum(c*mp.digamma(a) for a, c in offsets)/q
    if s == 1:
        slope = -mp.fsum(c*mp.stieltjes(1, a) for a, c in offsets)/q
        finite_part = slope + (mp.euler-mp.log(q))*residue
        out["residue"] = components(residue, True)
        out["finite_part"] = components(finite_part, True)
        out["euler_kronecker"] = components(finite_part/residue, True)
    else:
        if negative:
            n = -int(s)
            z = negative_zeta(n, Fraction(1))
            ell = special(n)
        else:
            z = mp.zeta(s)
            ell = hurwitz(s)
        value = z*ell
        slope = mp.zeta(s, derivative=1)*numeric(ell)
        slope += numeric(z)*(hurwitz(s, 1)-mp.log(q)*numeric(ell))
        out["quadratic"] = components(value, real)
        out["quadratic_d"] = components(slope, real)
        if real:
            out["real_quadratic"] = out["quadratic"]
            out["real_quadratic_d"] = out["quadratic_d"]
    a = int(d < 0)

    def arch_log_derivative(t):
        return (mp.log(q)+mp.digamma(t/2)+mp.digamma((t+a)/2))/2-mp.log(mp.pi)

    if s in (0, 1):
        out["xi"] = components(special(0)/2 if d < 0 else mp.sqrt(q)*residue/2)
        if s == 1:
            scale = mp.sqrt(q)/(mp.pi if d < 0 else 1)
            slope = scale*(finite_part+residue*(1+arch_log_derivative(mp.mpf(1))))/2
        elif d < 0:
            # Differentiate at zero directly. For imaginary fields
            # s A(s)/2 = 1 + alpha s + O(s^2), with A the gamma
            # multiplier. This reuses the ordinary value and slope.
            alpha = mp.log(q)/2-mp.euler-mp.log(2*mp.pi)
            slope = (1-alpha)*numeric(value)-slope
        else:
            # Here s^2 A(s)/4 = 1 + alpha s + O(s^2) and L(0)=0.
            # The quadratic coefficient of zeta_K is zeta'(0)L'(0)
            # + zeta(0)L''(0)/2. Avoid a full Stieltjes sum at 1.
            alpha = mp.log(q)/2-mp.euler-mp.log(mp.pi)
            dl = -2*slope
            ddl = hurwitz(s, 2)-2*mp.log(q)*dl
            quadratic = -mp.log(2*mp.pi)*dl/2-ddl/4
            slope = 2*((1-alpha)*slope-quadratic)
        out["xi_d"] = components(slope, True)
        return out

    # Use the two real gamma factors for both signatures, including
    # their half-step separation in the imaginary quadratic case.
    t = 1-s if negative else s
    if negative:
        z, ell = mp.zeta(t), hurwitz(t)
        value = z*ell
        slope = mp.zeta(t, derivative=1)*ell+z*(hurwitz(t, 1)-mp.log(q)*ell)
    gamma = mp.gamma(t/2)*mp.gamma((t+a)/2)/mp.pi**(t+mp.mpf(a)/2)
    scale = mp.power(q, t/2)*gamma
    completed = scale*value
    d_completed = scale*(slope+value*arch_log_derivative(t))
    if negative:
        d_completed = -d_completed
    d_xi = ((2*s-1)*completed+s*(s-1)*d_completed)/2
    line = mp.re(s) == mp.mpf("0.5")
    if line:
        d_completed = mp.mpc(0, mp.im(d_completed))
        d_xi = mp.mpc(0, mp.im(d_xi))
    out["completed"] = components(completed, real or line)
    out["completed_d"] = components(d_completed, real)
    out["xi"] = components(s*(s-1)*completed/2, real or line)
    out["xi_d"] = components(d_xi, real)
    return out


def xi(s):
    if s in (0, 1):
        slope = (2+mp.euler-mp.log(4*mp.pi))/4
        return {"xi": components(Fraction(1, 2)),
                "xi_d": components(slope if s else -slope, True)}
    reflect = mp.re(s) < mp.mpf("0.5")
    if reflect:
        s = 1-s
    line = mp.re(s) == mp.mpf("0.5")
    value = mp.zeta(s)
    factor = mp.gamma(s/2)*mp.pi**(-s/2)/2
    log_d = (mp.digamma(s/2)-mp.log(mp.pi))/2
    z = s*(s-1)*value*factor
    d = factor*((2*s-1)*value + s*(s-1)*(mp.zeta(s, derivative=1)+log_d*value))
    if reflect:
        d = -d
    if line:
        d = mp.mpc(0, mp.im(d))
    return {"xi": components(z, not mp.im(s) or line),
            "xi_d": components(d, not mp.im(s))}


def reference(row):
    family, _, shift, x, y, *args = row
    s = (mp.mpc(x, y) if y else mp.mpf(x))/(1 << shift)
    if family == "gram":
        point = mp.grampoint(args[0])
        if not 9 < point < (1 << 30):
            raise ArithmeticError(f"Gram reference outside increasing branch for {row}")
        return {"gram": components(point, True),
                "theta_d": components(mp.siegeltheta(mp.im(s), derivative=1), True)}
    if family == "finite":
        return finite_reference(row, s)
    if family == "quadratic":
        return quadratic_reference(s, args[0])
    if family == "sums":
        return sums(args)
    if family == "periodic":
        return periodic_reference(s, args)
    if family == "l":
        return l_reference(s, args)
    if family == "critical":
        t = mp.im(s)
        return {"theta": components(mp.siegeltheta(t), True),
                "hardy_z": components(mp.siegelz(t), True),
                "hardy_z_d": components(mp.siegelz(t, derivative=1), True),
                **xi(s)}
    if family == "stieltjes":
        a, b, n = args
        return {"stieltjes": components(mp.stieltjes(n,mp.mpf(a)/b),True)}
    if family == "high_gamma":
        value = mp.gamma(s)
        normalized = mp.mpc(mp.ldexp(value.real, args[0]), mp.ldexp(value.imag, args[0]))
        return {"scaled_gamma": components(normalized),
                "log_gamma": components(mp.loggamma(s)),
                "theta": components(mp.siegeltheta(mp.im(s)), True)}
    if family == "gamma":
        real = mp.gamma(s/2)*mp.pi**(-s/2)
        complex_place = 2*mp.gamma(s)*(2*mp.pi)**(-s)
        return {"gamma": components(mp.gamma(s)),
                "log_gamma": components(mp.loggamma(s)),
                "gamma_r": components(real),
                "gamma_c": components(complex_place),
                "gamma_r_d": components(real*(mp.digamma(s/2)-mp.log(mp.pi))/2),
                "gamma_c_d": components(complex_place*(mp.digamma(s)-mp.log(2*mp.pi)))}
    if family == "psi":
        return {"psi": components(mp.digamma(s), not y),
                "polygamma": components(mp.psi(args[0], s), not y),
                "gamma": components(mp.gamma(s), not y),
                "log_gamma": components(mp.loggamma(s))}
    negative = not y and s <= 0 and mp.isint(s)
    if family == "alternating":
        if negative:
            n = -int(s)
            eta = (1 - 2**(n+1))*negative_zeta(n, Fraction(1))
            beta = Fraction(int(mp.eulernum(n)), 2)
        else:
            eta, beta = mp.altzeta(s), mp.dirichlet(s, [0, 1, 0, -1])
        ln2 = mp.log(2)
        if s == 1:
            eta_d = ln2*(mp.euler-ln2/2)
        else:
            power = mp.power(2, 1-s)
            eta_d = ln2*power*mp.zeta(s)+(1-power)*mp.zeta(s, derivative=1)
        beta_d = mp.dirichlet(s, [0, 1, 0, -1], derivative=1)
        return {"eta": components(eta, not y), "beta": components(beta, not y),
                "eta_d": components(eta_d, not y), "beta_d": components(beta_d, not y)}
    offset = Fraction(*args) if args else Fraction(1)
    a = numeric(offset)
    out = xi(s) if family == "zeta" else {}
    if s == 1:
        regular, slope = -mp.digamma(a), -mp.stieltjes(1, a)
    else:
        v, d = mp.zeta(s, a), mp.zeta(s, a, 1)
        regular, slope = v - 1/(s-1), d + 1/(s-1)**2
        if negative:
            v = negative_zeta(-int(s), offset)
            regular = v + Fraction(1, 1-int(s))
        out[family] = components(v, not y)
        out[family+"_d"] = components(d, not y)
        if family == "zeta" and v:
            out["zeta_log_d"] = components(d/numeric(v), not y)
            if not y:
                out["real_zeta_log_d"] = out["zeta_log_d"]
    out["regular"] = components(regular, not y)
    out["regular_d"] = components(slope, not y)
    if family == "hurwitz" and offset.denominator.bit_count() == 1:
        out.update({"float_"+name: value for name, value in out.items()})
    return out


def rounded(row, guard):
    p = row[1]
    # Two extra shift lengths account for the double pole of ζ′.
    extra = 2*row[2]
    if row[0] == "alternating":
        # The beta derivative decays like ln(3) 3^(-s).
        extra += 2*max(0, row[3] >> row[2])
    if row[0] == "gamma":
        # On a diagonal near zero the imaginary component of a
        # gamma-factor derivative can be a dyadic plus O(|s|).
        extra += row[2]
    if row[0] == "gram":
        # Allow for cancellation near the stationary point. Tiny
        # heights with small numerators need only a few extra bits.
        extra = row[4].bit_length()
    if row[0] == "finite" and row[4]:
        # A tiny imaginary displacement may expose a higher-order zero.
        extra += 2*row[2] + max((abs(a).bit_length() for a in row[5:]), default=0)
        extra += max(0, row[3] >> row[2]) * (len(row)-5).bit_length()
    if row[0] == "quadratic":
        # A pole in each Hurwitz summand cancels before differentiation
        # and multiplication by ζ. Allow for a second cancellation in
        # the imaginary component of the product rule near 1+it.
        extra += 2*row[2]
    if row[0] == "periodic":
        extra += 2*row[2]
    if row[0] == "l":
        # Λ′ on a diagonal at 1 can have imaginary part exactly
        # dyadic to relative order |s−1|³. At it, two missing Euler
        # factors can give a higher-order zero after differentiation.
        # Dividing at a triple zero can consume three shift lengths
        # before resolving either correction to the logarithmic pole.
        extra += (4 if row[5] == 30 else 2)*row[2]
    if row[0] == "stieltjes":
        extra += 64 + row[7]
    if row[0] == "psi" and row[3] <= 0 and row[3] % (1 << row[2]) == 0:
        # At a pole either component can be smaller than the dominant
        # singular term by (order+2) powers of the displacement.
        extra = (row[5]+2)*row[2]
    if row[0] == "psi" and row[3] < 0 and (not row[4] or 2*row[3] % (1 << row[2]) == 0):
        # For negative integral and half-integral real parts, equal
        # distances to poles can cancel a whole component of the
        # leading terms, even off the real axis.
        extra += 6 * row[5]
    if row[0] == "psi" and 2*row[3] == 1 << row[2]:
        # The reflection formula can make one component exponentially
        # small, of order exp(−2π |Im s|), on this line.
        extra += 10*abs(row[4]) // (1 << row[2])
    with mp.workprec(p + extra + guard):
        def exact(x):
            if isinstance(x, Fraction):
                return x
            if not mp.isfinite(x):
                raise ArithmeticError(f"nonfinite mpmath reference for {row}")
            mantissa, exponent = mp.frexp(x)
            return int(mp.ldexp(mantissa, mp.mp.prec)) * TWO**(exponent-mp.mp.prec)

        output = {}
        for key, value in reference(row).items():
            parts = tuple(map(exact, value))
            for i, mode in enumerate(BINARY):
                for j, x in enumerate(parts):
                    output[key, i, j] = binary(x, p, mode)
        return output


def compare(case, row, line):
    fields = line.split()
    integer = row[0] == "finite" and not row[4] and row[3] % (1 << row[2]) == 0
    if integer:
        expected = finite_integer(row[5:], row[3] >> row[2])
        if fields[0] != "exact" or Fraction(fields[1]) != expected:
            raise ValueError(f"incorrect exact Dirichlet sum at case {case}")
        fields = fields[2:]
    actual = {}
    while fields:
        key, *v = fields[:11]
        fields = fields[11:]
        if len(v) != 2*len(BINARY) or (key, 0, 0) in actual:
            raise ValueError(f"malformed or duplicate group {key} for case {case}")
        for i, x in enumerate(v):
            actual[key, i//2, i % 2] = x
    first, second = rounded(row, 80), rounded(row, 160)
    if actual.keys() != second.keys() or first.keys() != second.keys():
        raise ValueError(f"unexpected output for case {case}: {line}")
    if first != second:
        first, second = second, rounded(row, 320)
    counts = Counter(cases=1)
    if integer:
        counts["exact_integer"] += 1
    for key, want in second.items():
        name, i, j = key
        got = actual[key]
        if first[key] != want:
            label = "uncertain_reference"
        elif not got[0].isalpha() and Fraction(got) == want:
            counts["passed"] += 1
            continue
        else:
            label = "mismatch"
        if not counts[label]:
            request = row
            if row[0] == "finite" and len(row) > 300:
                terms = {j: a for j, a in enumerate(row[5:], 1) if a}
                request = (*row[:5], len(row)-5, terms)
            print(f"{label} case={case} request={request} {name} mode={BINARY[i]} "
                  f"component={j} expected={want} actual={got}", flush=True)
        counts[label] += 1
    return counts


def cpu_time():
    t = os.times()
    return t.user + t.system + t.children_user + t.children_system


def adapter_row(row):
    if row[0] != "sparse":
        return row
    terms = row[5]
    a = [0]*max(terms)
    for j, value in terms.items():
        a[j-1] = value
    return ("finite", *row[1:5], *a)


def batch(args):
    start = cpu_time()
    executable, cases = args
    cases = [(k, adapter_row(row)) for k, row in cases]
    data = "".join(" ".join(map(str, row))+"\n" for _, row in cases)
    lines = subprocess.check_output([executable], input=data, text=True).splitlines()
    counts = Counter()
    for (case, row), output in zip(cases, lines, strict=True):
        counts += compare(case, row, output)
    return counts, cpu_time() - start


def compile_adapter(directory):
    (directory / "Cargo.toml").write_text(f"""
[package]
name = "analytic-differential"
version = "0.0.0"
edition = "2024"

[[bin]]
name = "analytic-differential"
path = {json.dumps(str(ROOT / "tools/analytic_differential.rs"))}

[dependencies.puremp]
path = {json.dumps(str(ROOT))}
default-features = false
features = ["lfunctions"]
""")
    subprocess.run(["cargo", "build", "--offline", "--release", "--target-dir", "target"],
                   cwd=directory, check=True)
    suffix = ".exe" if os.name == "nt" else ""
    return directory / "target/release" / ("analytic-differential" + suffix)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=925)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--cases", type=int, default=14)
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--random-only", action="store_true")
    families = (*FAMILIES, "periodic", "stieltjes", "gamma", "poles", "origin", "quadratic",
                "finite", "sparse", "high_gamma", "heights", "high_hurwitz", "log_derivatives", "gram")
    parser.add_argument("--family", choices=families,
                        help="restrict random sampling to one analytic family")
    args = parser.parse_args()
    if args.cases < 0 or args.jobs < 1 or args.start < 0:
        parser.error("invalid count, start or worker count")
    cases = [] if args.random_only else list(enumerate(FIXED, -len(FIXED)))
    cases += [(k, generated(args.seed, k, args.family))
              for k in range(args.start, args.start+args.cases)]
    if not cases:
        parser.error("no requests")
    print(f"seed={args.seed} start={args.start} cases={len(cases)} jobs={args.jobs} "
          f"family={args.family or 'mixed'} mpmath={mp.__version__}", flush=True)
    with tempfile.TemporaryDirectory() as tmp:
        executable = compile_adapter(Path(tmp))
        counts = Counter()
        start = time.monotonic()
        batches = [(executable, cases[j:j+5]) for j in range(0, len(cases), 5)]
        cpu = 0.0
        with ProcessPoolExecutor(max_workers=args.jobs) as workers:
            for i, (group, seconds) in enumerate(workers.map(batch, batches), 1):
                counts += group
                cpu += seconds
                if i % 20 == 0 or i == len(batches):
                    print(f"elapsed={time.monotonic()-start:.1f}s worker_cpu={cpu:.1f}s "
                          f"{dict(counts)}", flush=True)
        if counts["mismatch"] or counts["uncertain_reference"]:
            raise SystemExit(1)


if __name__ == "__main__":
    main()
