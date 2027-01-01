#!/usr/bin/env python3
"""Check puremp special functions, distributions and matrices with optional mpmath references."""

import argparse
from collections import defaultdict
from dataclasses import dataclass
from decimal import Decimal
from fractions import Fraction
from pathlib import Path
import random

from differential import BINARY, TWO, binary

try:
    import mpmath as mp
except ImportError as exc:
    raise SystemExit("Install mpmath in the development environment for this check") from exc
from puremp import Float, FloatMatrix, RoundingMode, __version__, stats


def exact_result(value, bits):
    """Recover the exact dyadic from the wrapper, preserving its full precision."""
    significand, _, precision = value.to_exact_string().partition("@")
    if int(precision) != bits:
        raise AssertionError(f"wanted {bits} bits, got {precision}")
    digits, _, exponent = significand.partition("p")
    # The 16,384-bit precision limit can exceed Python's integer digit
    # limit. A decimal constructor reads the exact integer without changing
    # the interpreter-wide limit.
    return int(Decimal(digits)) * TWO ** int(exponent or 0)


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
                # A unit in the last place in the reference's binade.
                return result, rational, TWO ** (exponent - bits)
            previous = result
    raise ArithmeticError("inconsistent mpmath reference at 1024 extra bits")


def inverse(f, q, upper):
    """Bisection of a strictly increasing elementary CDF at exact dyadic q."""
    lo, hi = mp.mpf(0), mp.mpf(upper)
    if not f(lo) < q < f(hi):
        raise ValueError("root is outside reference bracket")
    for _ in range(mp.mp.prec + 32):
        mid = (lo + hi) / 2
        if mid == lo or mid == hi:
            return mid
        y = f(mid)
        if y == q:
            return mid
        if y < q:
            lo = mid
        else:
            hi = mid
    raise ArithmeticError("reference inverse did not converge")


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
    yield "airy_ai", 300, (), lambda: mp.airyai(300)
    yield "airy_bi", -300, (), lambda: mp.airybi(-300)
    yield "bessel_i", 20000, (2,), lambda: mp.besseli(2, 20000)
    yield "bessel_j", 20000, (-3,), lambda: mp.besselj(-3, 20000)
    yield "bessel_y", 20000, (2,), lambda: mp.bessely(2, 20000)
    yield "bessel_k", 20000, (2,), lambda: mp.besselk(2, 20000)
    yield "fresnel_c", 120.125, (), lambda: mp.fresnelc(120.125)
    yield "fresnel_s", 120.125, (), lambda: mp.fresnels(120.125)
    yield "si", -4096, (), lambda: mp.si(-4096)
    yield "ci", 4096, (), lambda: mp.ci(4096)
    # Cin(x) = z 2F3(1,1; 3/2,2,2; -z), z = x^2/4.
    yield "cin", -2.0**-80, (), lambda: (
        mp.mpf(2)**-162 * mp.hyp2f3(1, 1, 1.5, 2, 2, -mp.mpf(2)**-162))
    yield "shi", -4096, (), lambda: mp.shi(-4096)
    yield "chi", 4096, (), lambda: mp.chi(4096)
    yield "ei", 4096, (), lambda: mp.ei(4096)
    yield "e1", 4096, (), lambda: mp.e1(4096)
    yield "lambert_w", -0.3678794411714423, (), lambda: mp.lambertw(-0.3678794411714423)

    yield "erfcx", 64, (), lambda: mp.exp(4096) * mp.erfc(64)
    yield "logaddexp", 1000, (999,), lambda: 1000 + mp.log1p(mp.exp(-1))
    yield "logsubexp", 1000, (999,), lambda: 1000 + mp.log1p(-mp.exp(-1))
    yield "logsubexp", 1, (1 - 2.0**-53,), lambda: 1 + mp.log(-mp.expm1(-mp.mpf(2)**-53))
    yield "log1mexp", -2.0**-100, (), lambda: mp.log(-mp.expm1(-mp.mpf(2)**-100))
    yield "dawson", 5, (), lambda: mp.sqrt(mp.pi) * mp.erfi(5) * mp.exp(-25) / 2
    yield "erfi", -32, (), lambda: mp.erfi(-32)
    yield "struve_h", 60, (-3,), lambda: mp.struveh(-3, 60)
    yield "struve_l", 0.125, (-2,), lambda: mp.struvel(-2, 0.125)
    yield "spherical_bessel_j", 2.0**-80, (8,), lambda: (
        mp.sqrt(mp.pi * 2**79) * mp.besselj(8.5, 2.0**-80))
    yield "spherical_bessel_y", -16, (3,), lambda: mp.sqrt(mp.pi / 32) * mp.bessely(3.5, 16)
    yield "spherical_bessel_i", 60, (5,), lambda: mp.sqrt(mp.pi / 120) * mp.besseli(5.5, 60)
    yield "spherical_bessel_k", 60, (5,), lambda: mp.sqrt(mp.pi / 120) * mp.besselk(5.5, 60)
    yield "hypergeometric_0f1", 0.25, (1.5,), lambda: mp.hyp0f1(1.5, 0.25)
    yield "hypergeometric_1f1", -2, (0.25, 0.75), lambda: mp.hyp1f1(0.25, 0.75, -2)
    yield "hypergeometric_2f1", 0.5, (0.25, 0.5, 1.5), lambda: mp.hyp2f1(0.25, 0.5, 1.5, 0.5)
    for argument in (-31, 1 - 2.0**-30, 1):
        yield "hypergeometric_2f1", argument, (0.25, 0.75, 1.5), (
            lambda argument=argument: mp.hyp2f1(0.25, 0.75, 1.5, argument))
    yield "hypergeometric_pfq", 0.5, ((0.25, 0.75, 1.25), (0.5, 2.5)), lambda: (
        mp.hyper([0.25, 0.75, 1.25], [0.5, 2.5], 0.5))
    yield "legendre", 0.25, (7,), lambda: mp.legendre(7, 0.25)
    yield "hermite", 0.25, (7,), lambda: mp.hermite(7, 0.25)
    yield "laguerre", 0.25, (7,), lambda: mp.laguerre(7, 0, 0.25)
    yield "chebyshev_t", 0.25, (7,), lambda: mp.chebyt(7, 0.25)
    yield "chebyshev_u", 0.25, (7,), lambda: mp.chebyu(7, 0.25)

    # Direct and inverse distribution checks, including tails smaller than
    # one ulp at one. Choose parameters with independent elementary identities.
    yield "Normal.sf", stats.Normal(), (8,), lambda: mp.erfc(8 / mp.sqrt(2)) / 2
    yield "ChiSquared.isf", stats.ChiSquared(2), (2.0**-200,), lambda: 400 * mp.log(2)
    yield "Exponential.isf", stats.Exponential(3), (2.0**-100,), lambda: 100 * mp.log(2) / 3
    yield "StudentT.cdf", stats.StudentT(1), (2,), lambda: mp.mpf(1) / 2 + mp.atan(2) / mp.pi
    yield "FisherF.quantile", stats.FisherF(2, 2), (0.25,), lambda: mp.mpf(1) / 3
    yield "Uniform.pdf", stats.Uniform(-2, 3), (0,), lambda: mp.mpf(1) / 5
    yield "StudentT.sf", stats.StudentT(3), (4,), lambda: mp.betainc(
        mp.mpf("1.5"), mp.mpf("0.5"), 0, mp.mpf(3) / 19, regularized=True) / 2
    yield "Normal.quantile", stats.Normal(), (0.125,), lambda: -mp.sqrt(2) * mp.erfinv(0.75)
    yield "FisherF.sf", stats.FisherF(3, 4), (2,), lambda: mp.betainc(
        2, mp.mpf("1.5"), 0, mp.mpf(2) / 5, regularized=True)
    yield "ChiSquared.pdf", stats.ChiSquared(4), (6,), lambda: mp.mpf("1.5") * mp.exp(-3)
    yield "Exponential.cdf", stats.Exponential(3), (2.0**-75,), lambda: -mp.expm1(-3 * mp.mpf(2)**-75)
    yield "Uniform.isf", stats.Uniform(-1, 4), (0.125,), lambda: mp.mpf("3.375")


    yield "Normal.logcdf", stats.Normal(), (20,), lambda: mp.log1p(-mp.erfc(20 / mp.sqrt(2)) / 2)
    yield "Gamma.logsf", stats.Gamma(2, 2), (2000,), lambda: mp.log(1001) - 1000
    yield "Beta.cdf", stats.Beta(2, 3), (0.375,), lambda: mp.mpf(0.375)**2 * (
        6 - 8 * mp.mpf(0.375) + 3 * mp.mpf(0.375)**2)
    yield "Weibull.sf", stats.Weibull(2, 3), (1,), lambda: mp.exp(-mp.mpf(1) / 9)
    yield "LogNormal.logpdf", stats.LogNormal(), (2,), lambda: -(
        mp.log(2) + mp.log(2 * mp.pi) / 2 + mp.log(2)**2 / 2)
    yield "Cauchy.sf", stats.Cauchy(), (256,), lambda: mp.atan(mp.mpf(1) / 256) / mp.pi
    yield "Logistic.logsf", stats.Logistic(), (64,), lambda: -64 - mp.log1p(mp.exp(-64))
    yield "Binomial.pmf", stats.Binomial(17, 0.25), (7,), lambda: (
        mp.binomial(17, 7) * mp.mpf(0.25)**7 * mp.mpf(0.75)**10)
    yield "Poisson.logpmf", stats.Poisson(3), (12,), lambda: 12 * mp.log(3) - 3 - mp.log(mp.factorial(12))
    yield "Poisson.sf", stats.Poisson(2), (3,), lambda: 1 - mp.exp(-2) * mp.mpf(19) / 3
    yield "NegativeBinomial.logcdf", stats.NegativeBinomial(1, 0.5), (196,), lambda: (
        mp.log1p(-mp.mpf(2)**-197))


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
    for kind in "jyik":
        f = getattr(mp, "bessel" + kind)
        yield "spherical_bessel_" + kind, x, (abs(n),), (
            lambda f=f: mp.sqrt(mp.pi / (2 * x)) * f(abs(n) + 0.5, x))
    yield "struve_h", x, (n,), lambda: mp.struveh(n, x)
    yield "struve_l", x, (n,), lambda: mp.struvel(n, x)
    yield "erfi", s, (), lambda: mp.erfi(s)
    yield "hypergeometric_2f1", -x, (a / 4, b / 4, 1.5), lambda: mp.hyp2f1(a / 4, b / 4, 1.5, -x)
    yield "hypergeometric_pfq", s, ((t, a), (b, 1.5)), lambda: mp.hyper([t, a], [b, 1.5], s)
    yield "airy_ai", s, (), lambda: mp.airyai(s)
    yield "airy_bi", s, (), lambda: mp.airybi(s)
    z = (2 * rng.randrange(-256, 64) + 1) / 128
    order = rng.randrange(2, 11)
    yield "polylog", z, (order,), lambda: mp.polylog(order, z)

    # Closed forms for the forward integrals make the inverse checks
    # independent of both the Rust series and mpmath's inverse solvers.
    def gamma2(y):
        return 1 - (1 + y) * mp.exp(-y)

    def beta23(y):
        return y * y * (6 - 8 * y + 3 * y * y)

    yield "gamma_p_inv", 2, (t,), lambda: inverse(gamma2, t, 16)
    yield "gamma_q_inv", 2, (t,), lambda: inverse(gamma2, 1 - t, 16)
    yield "regularized_beta_inv", 2, (3, t), lambda: inverse(beta23, t, 1)
    yield "regularized_beta_complement_inv", 2, (3, t), lambda: inverse(beta23, 1 - t, 1)
    yield "lambert_w", x, (), lambda: mp.lambertw(x)
    yield "lambert_wm1", -t / 4, (), lambda: mp.lambertw(-t / 4, -1)
    yield "si", s, (), lambda: mp.si(s)
    yield "ci", x, (), lambda: mp.ci(x)
    yield "cin", -x, (), lambda: mp.euler + mp.log(x) - mp.ci(x)
    yield "shi", s, (), lambda: mp.shi(s)
    yield "chi", x, (), lambda: mp.chi(x)
    yield "ei", s, (), lambda: mp.ei(s)
    yield "e1", x, (), lambda: mp.e1(x)
    yield "fresnel_c", x, (), lambda: mp.fresnelc(x)
    yield "fresnel_s", x, (), lambda: mp.fresnels(x)
    characteristic = s / 8
    yield "elliptic_k", t, (), lambda: mp.ellipk(t)
    yield "elliptic_e", t, (), lambda: mp.ellipe(t)
    yield "elliptic_pi", t, (characteristic,), lambda: mp.ellippi(characteristic, t)
    yield "elliptic_f", t, (s,), lambda: mp.ellipf(s, t)
    yield "incomplete_elliptic_e", t, (s,), lambda: mp.ellipe(s, t)
    yield "incomplete_elliptic_pi", t, (characteristic, s), lambda: mp.ellippi(characteristic, s, t)
    for op in ("sn", "cn", "dn"):
        yield "jacobi_" + op, t, (s,), lambda op=op: mp.ellipfun(op, s, t)


@dataclass
class Measurements:
    checks: int = 0
    nearest: Fraction = Fraction()
    directed: Fraction = Fraction()

    def record(self, mode, error):
        self.checks += 1
        if mode == RoundingMode.NEAREST:
            self.nearest = max(self.nearest, error)
        else:
            self.directed = max(self.directed, error)


def check(cases, bits, results):
    count = 0
    for name, x, args, evaluate in cases:
        receiver = x if "." in name else Float(x, max(bits, 53))
        operation = getattr(receiver, name.split(".")[-1])
        try:
            expected, approximate, ulp = reference(evaluate, bits)
            for mode in RoundingMode:
                value = operation(*args, precision=bits, rounding=mode)
                actual = exact_result(value, bits)
                if actual != expected[int(mode)]:
                    raise AssertionError(
                        f"{mode.name} got {value.to_exact_string()}, expected "
                        f"{expected[int(mode)].numerator:#x}/{expected[int(mode)].denominator:#x}"
                    )
                results[name].record(mode, abs(actual - approximate) / ulp)
                count += 1
        except Exception as exc:
            label = name if "." in name else f"Float({x!r}).{name}"
            raise AssertionError(f"{label}{args} at {bits} bits") from exc
    return count


def check_matrices(options):
    """Test matrix approximations separately from certified scalar rounding."""
    p = max(32, options.precision)
    rng = random.Random(options.seed)
    measurements = defaultdict(lambda: (0, 0))

    def number(value):
        # Decode the exact native result before raising the reference precision.
        r = exact_result(value, p)
        return mp.mpf(r.numerator) / r.denominator

    def matrix(a):
        return mp.matrix([[number(x) for x in row] for row in a])

    def check(name, result, reference):
        if (result.rows, result.cols) != (reference.rows, reference.cols):
            raise AssertionError(f"{name} dimension mismatch")
        for i in range(result.rows):
            for j in range(result.cols):
                y = reference[i, j]
                error = abs(result[i, j] - y) / max(1, abs(y))
                scaled = mp.ldexp(error, p)
                # A numerical decomposition can lose low bits. The small
                # matrices below are deliberately well-conditioned.
                if not mp.isfinite(scaled) or scaled > 256:
                    raise AssertionError(f"{name}[{i},{j}] at {p} bits: scaled error {scaled}")
                count, worst = measurements[name]
                measurements[name] = (count + 1, max(worst, scaled))

    with mp.workprec(p + 192):
        for i in range(options.cases + 1):
            a = 2 if not i else rng.randint(16, 32) / 16
            b = 0.25 if not i else rng.choice([-1, 1]) * rng.randint(1, 12) / 16
            # Known eigenvectors (1,1) and (1,-1) give independent spectral
            # references, avoiding the library's Schur algorithm.
            x = FloatMatrix([[a, b], [b, a]], p)
            original = matrix(x)
            for name, function in (("exp", mp.exp), ("log", mp.log), ("sqrt", mp.sqrt),
                                   ("pow", lambda v: mp.power(v, mp.mpf("0.75")))):
                lo, hi = function(a - b), function(a + b)
                ref = mp.matrix([[hi + lo, hi - lo], [hi - lo, hi + lo]]) / 2
                y = x.pow(0.75) if name == "pow" else getattr(x, name)()
                check(name, matrix(y), ref)

            # A X + X A = I has X = inv(A) / 2 for these positive definite A.
            identity = FloatMatrix([[1, 0], [0, 1]], p)
            check("Sylvester", matrix(x.solve_sylvester(x, identity)), original**-1 / 2)
            q, r = x.qr()
            q, r = matrix(q), matrix(r)
            check("QR product", q * r, original)
            check("QR orthogonality", q.T * q, mp.eye(2))
            u, s, vt = x.svd()
            s = [number(v) for v in s]
            check("singular values", mp.matrix(s), mp.matrix([a + abs(b), a - abs(b)]))
            check("SVD product", matrix(u) * mp.diag(s) * matrix(vt), original)

            # Real input with a complex conjugate pair. Check the eigenvalues
            # and eigenvector residuals without assuming vector phases.
            z = FloatMatrix([[a, -b], [b, a]], p)
            values, vectors = z.eigen()

            def complex_number(v):
                return mp.mpc(number(v.real), number(v.imag))

            values = list(map(complex_number, values))
            v = mp.matrix([list(map(complex_number, row)) for row in vectors])
            check("eigenvalues", mp.matrix(sorted(values, key=mp.im)),
                  mp.matrix([mp.mpc(a, -abs(b)), mp.mpc(a, abs(b))]))
            check("eigenvectors", matrix(z) * v, v * mp.diag(values))
            check("eigenvector norms", v.H * v, mp.eye(2))

            # Verify the reported bounds as exact rational inequalities.
            result = x.solve_refined([1, 0])
            x0, x1 = (exact_result(item, p) for item, in result.solution)
            a, b = Fraction(a), Fraction(b)
            det = a**2 - b**2
            residual = max(abs(a*x0 + b*x1 - 1), abs(b*x0 + a*x1))
            error = max(abs(x0 - a/det), abs(x1 + b/det))
            if residual > exact_result(result.residual_bound, result.residual_bound.precision):
                raise AssertionError("refined residual exceeds bound")
            if error > exact_result(result.error_bound, result.error_bound.precision):
                raise AssertionError("refined error exceeds bound")
    return p, measurements


def write_report(options, results, total, matrices):
    lines = [
        "# Special function accuracy",
        "",
        f"All {total:,} comparisons with mpmath {mp.__version__} passed for puremp "
        f"{__version__} at {options.precision} bits.",
        f"Seed `{options.seed}`, {options.cases} random cases per sampled function "
        "plus fixed boundary cases.",
        "",
        "Each check compares the complete binary result against a reference that "
        "agrees after rounding at two increasing working precisions. Errors are "
        "estimated in units of the last place (ULP) at the reference magnitude. "
        "The directed column includes all four directed modes. These sampled "
        "errors do not prove a global bound.",
        "",
        "| Function | Checks | Largest nearest error (ULP) | Largest directed error (ULP) |",
        "|---|---:|---:|---:|",
    ]
    for name, row in sorted(results.items()):
        lines.append(f"| `{name}` | {row.checks} | {float(row.nearest):.8g} | "
                     f"{float(row.directed):.8g} |")
    p, rows = matrices
    lines.extend([
        "", f"## Numerical matrix checks at {p} bits", "",
        "Each error is the absolute difference divided by max(1, |reference|), "
        "then multiplied by 2 raised to the output precision. These small, "
        "well-conditioned cases allow up to 256 in this scale. The matrix "
        "calculations use at least 32 bits. Each refined solve also passed "
        "an exact rational check of both reported bounds.", "",
        "| Operation | Entries | Largest scaled error |", "|---|---:|---:|",
    ])
    for name, (count, worst) in sorted(rows.items()):
        lines.append(f"| {name} | {count} | {float(worst):.8g} |")
    options.report.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=3927591)
    parser.add_argument("--precision", type=int, default=96, help="output precision in bits")
    parser.add_argument("--cases", type=int, default=12, help="random cases per function")
    parser.add_argument("--report", type=Path, help="write a Markdown accuracy table")
    options = parser.parse_args()
    if not 1 <= options.precision <= 16384 or options.cases < 0:
        parser.error("precision must be 1..16384 and cases must be nonnegative")
    print(f"mpmath={mp.__version__} seed={options.seed} precision={options.precision} "
          f"cases={options.cases}", flush=True)
    rng = random.Random(options.seed)
    results = defaultdict(Measurements)
    total = check(fixed(), options.precision, results)
    for _ in range(options.cases):
        total += check(sample(rng), options.precision, results)
    matrices = check_matrices(options)
    if options.report:
        write_report(options, results, total, matrices)
    checks = sum(count for count, _ in matrices[1].values())
    print(f"Passed {checks} matrix comparisons and {options.cases + 1} refined solve checks")
    print(f"Passed {total} special-function comparisons")


if __name__ == "__main__":
    main()
