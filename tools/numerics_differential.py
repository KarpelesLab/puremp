#!/usr/bin/env python3
"""Compare Rust numerical solvers and L-functions against analytic and mpmath results."""

import argparse
from fractions import Fraction
from itertools import permutations
import json
from pathlib import Path
import random
import subprocess
import tempfile

from differential import BINARY, TWO, binary

try:
    import mpmath as mp
except ImportError as exc:
    raise SystemExit("Install mpmath in the development environment for this check") from exc

ROOT = Path(__file__).resolve().parents[1]
GRID = (-3, -2.75, -1, 0, 0.25, 1.5, 2, 2.5, 4)
# Modulus, real and imaginary numerators, common binary shift. The two
# near-critical inputs differ from Re(s) = 1/2 by exactly 2^-20.
L_INPUTS = (
    (1, (1 << 19) + 1, 113 << 17, 20),
    (4, 3, 0, 1),
    (8, 1, 0, 0),
    (5, 2, 11, 2),
    (7, (1 << 19) - 1, 9 << 17, 20),
    (10, -3, -2, 2),
)


def run(requests):
    """Compile the batch adapter as an offline, temporary Cargo package."""
    with tempfile.TemporaryDirectory() as tmp:
        directory = Path(tmp)
        (directory / "Cargo.toml").write_text(f"""
[package]
name = "numerics-differential"
version = "0.0.0"
edition = "2024"

[[bin]]
name = "numerics-differential"
path = {json.dumps(str(ROOT / "tools/numerics_differential.rs"))}

[dependencies.puremp]
path = {json.dumps(str(ROOT))}
default-features = false
features = ["linalg", "complex", "numerics", "roots", "sparse", "fft", "lfunctions"]
""")
        data = "".join(" ".join(map(str, request)) + "\n" for request in requests)
        output = subprocess.check_output(
            ["cargo", "run", "--release", "--offline"], cwd=directory, text=True, input=data,
        )
    results = [{} for _ in requests]
    for line in output.splitlines():
        index, name, *fields = line.split()
        case = int(index)
        if not 0 <= case < len(results) or name in results[case]:
            raise ValueError(f"unexpected result {index} {name}")
        results[case][name] = [Fraction(field) for field in fields]
    return results


def direct_dft(values, rows, cols, *, inverse=False, half=False):
    """Sum each bin independently, with no FFT or row/column factorization."""
    size = rows * cols
    if len(values) != size:
        raise ValueError("invalid transform shape")
    step = mp.mpf(2 if inverse else -2) / size
    roots = [mp.expjpi(step * i) for i in range(size)]
    scale = size if inverse else 1
    count = cols // 2 + 1 if half else cols
    if rows == 1:
        return [mp.fsum(x * roots[j * k % size] for j, x in enumerate(values)) / scale
                for k in range(count)]
    # The phase in turns is ju/rows + kv/cols. Keep the indices integral
    # until lookup to avoid any binary64 arithmetic in the reference.
    points = [(j * cols, k * rows, values[j * cols + k])
              for j in range(rows) for k in range(cols)]
    return [mp.fsum(z * roots[(a * u + b * v) % size] for a, b, z in points) / scale
            for u in range(rows) for v in range(count)]


def direct_basis(values, rows, cols, kind, *, inverse=False):
    """Sum real basis products, transposing and normalizing each inverse."""
    def basis(n):
        # Tabulate one full period at the current reference precision.
        half = n + 1 if kind == "dst_i" else 2 * n
        trig = mp.cospi if kind == "dct" else mp.sinpi
        table = [trig(mp.mpf(i) / half) for i in range(2 * half)]

        def weight(i, k):
            j, mode = (k, i) if inverse else (i, k)
            if kind == "dst_i":
                index = (j + 1) * (mode + 1)
                num, den = 2, n + 1
            elif kind == "dst_ii":
                index = (2 * j + 1) * (mode + 1)
                num, den = (1 if mode == n - 1 else 2), n
            else:
                index = (2 * j + 1) * mode
                num, den = (1 if mode == 0 else 2), n
            value = table[index % len(table)]
            return value * num / den if inverse else value

        return [[weight(i, k) for i in range(n)] for k in range(n)]

    if rows == 1:
        return [mp.fdot(values, row) for row in basis(cols)]
    a, b = basis(rows), basis(cols)
    return [mp.fsum(values[j * cols + k] * a[u][j] * b[v][k]
                    for j in range(rows) for k in range(cols))
            for u in range(rows) for v in range(cols)]


def transform_reference(inputs):
    if inputs[0] == 3:
        _, n, m, *data = inputs
        z = [mp.mpc(a, b) / 8 for a, b in zip(data[::2], data[1::2])]
        a, b = z[:n], z[n+1:]
        x = list(map(mp.re, a))
        freq = direct_dft(x, 1, n, half=True)

        # Evaluate the Fourier series directly. Only non-endpoint
        # input modes have separate negative-frequency partners.
        def mode(k, j, length):
            angle = mp.mpf(2 * j * k) / length
            weight = 1 if k == 0 or 2*k == n else 2
            return weight * freq[k] * mp.expjpi(angle) / n

        def lag(y, k):
            return mp.fsum(a[j+k] * mp.conj(v) for j, v in enumerate(y) if 0 <= j+k < n)

        return {
            f"resample_{n}_{m}": [
                mp.fsum(mp.re(mode(k, j, m)) for k in range(min(n, m)//2 + 1))
                for j in range(m)
            ],
            f"complex_analytic_{n}": [
                mp.mpc(v, mp.fsum(mp.im(mode(k, j, n)) for k in range(1, (n+1)//2)))
                for j, v in enumerate(x)
            ],
            f"complex_correlate_{n}": [lag(b, k) for k in range(1-len(b), n)],
            f"complex_autocorrelate_{n}": [lag(a, k) for k in range(n)],
        }
    if inputs[0] == 2:
        _, rows, cols, *data = inputs
        z = [mp.mpc(a, b) / 8 for a, b in zip(data[::2], data[1::2])]
        x, y = list(map(mp.re, z)), list(map(mp.im, z))
        inverse = direct_dft(z, rows, cols, inverse=True)
        # The full spectrum behind the inverse real request is
        # Z[u,v] + conj(Z[-u,-v]). Its inverse is twice Re(IDFT(Z)).
        return {
            f"complex_fft2_{rows}x{cols}": direct_dft(z, rows, cols),
            f"complex_ifft2_{rows}x{cols}": inverse,
            f"complex_rfft2_{rows}x{cols}": direct_dft(x, rows, cols, half=True),
            f"irfft2_{rows}x{cols}": [2 * mp.re(v) for v in inverse],
            **{f"{prefix}{kind}2_{rows}x{cols}": direct_basis(v, rows, cols, kind, inverse=bool(prefix))
               for kind in ("dct", "dst_i", "dst_ii") for prefix, v in (("", x), ("i", y))},
        }
    if inputs[0] != 1:
        raise ValueError("invalid transform request")
    data = [mp.mpf(x) / 8 for x in inputs[1:]]
    n = len(data) // 2
    signal, spectrum = data[:n], data[n:]
    positive = [mp.mpc(spectrum[i], spectrum[i + 1]) for i in range(1, n - 1, 2)]
    full = [spectrum[0], *positive, spectrum[-1], *(mp.conj(x) for x in reversed(positive))]
    return {
        **{f"{prefix}{kind}_{n}": direct_basis(v, 1, n, kind, inverse=bool(prefix))
           for kind in ("dst_i", "dst_ii") for prefix, v in (("", signal), ("i", spectrum))},
        f"complex_rfft_{n}": direct_dft(signal, 1, n, half=True),
        f"irfft_{n}": [mp.re(x) for x in direct_dft(full, 1, n, inverse=True)],
    }


def spline_reference(kind, x, samples, left, right):
    """Solve a dense system in curvatures, independent of the Rust slope equations."""
    y = list(samples)
    n = len(x) - 1
    if kind == "periodic":
        y[n] = y[0]
    h = [x[i+1] - x[i] for i in range(n)]
    d = [(y[i+1] - y[i]) / h[i] for i in range(n)]
    a, rhs = mp.matrix(n+1), mp.matrix(n+1, 1)
    for i in range(1, n):
        a[i, i-1], a[i, i], a[i, i+1] = h[i-1], 2*(h[i-1]+h[i]), h[i]
        rhs[i] = 6*(d[i] - d[i-1])
    if kind == "natural":
        a[0, 0] = a[n, n] = 1
    elif kind == "clamped":
        a[0, 0], a[0, 1] = 2*h[0], h[0]
        a[n, n], a[n, n-1] = 2*h[-1], h[-1]
        rhs[0], rhs[n] = 6*(d[0] - left), 6*(right - d[-1])
    elif kind == "periodic":
        a[0, 0], a[0, n] = 1, -1
        a[n, n-1], a[n, n], a[n, 1] = h[-1], 2*(h[-1]+h[0]), h[0]
        rhs[n] = 6*(d[0] - d[-1])
    elif kind == "not_a_knot":
        a[0, 0], a[0, 1], a[0, 2] = h[1], -h[0]-h[1], h[0]
        a[n, n], a[n, n-1], a[n, n-2] = h[-2], -h[-1]-h[-2], h[-1]
    else:
        raise ValueError(kind)
    m = mp.lu_solve(a, rhs)
    out, area = [], mp.mpf(0)
    for i, width in enumerate(h):
        t = width * 3 / 8
        b = d[i] - width*(2*m[i]+m[i+1])/6
        c = m[i] / 2
        e = (m[i+1]-m[i]) / (6*width)
        out.extend([y[i] + b*t + c*t**2 + e*t**3, b + 2*c*t + 3*e*t**2, 2*c + 6*e*t])
        area += y[i]*width + b*width**2/2 + c*width**3/3 + e*width**4/4
    return [*out, area]


def akima_reference(inputs, modified):
    """Use exact secants and the normalized cubic Hermite basis on each interval."""
    x = list(map(Fraction, GRID))
    y = [Fraction(v, 8) for v in inputs]
    h = [b - a for a, b in zip(x, x[1:])]
    d = [(b - a) / w for a, b, w in zip(y, y[1:], h)]
    # Extend the sequence linearly on each end. Exact weights distinguish
    # a zero denominator from a very small change between secants.
    d = [3*d[0] - 2*d[1], 2*d[0] - d[1], *d, 2*d[-1] - d[-2], 3*d[-1] - 2*d[-2]]
    changes = [abs(a - b) + (abs(a + b)/2 if modified else 0) for a, b in zip(d, d[1:])]
    slopes = []
    for i in range(len(x)):
        left, right = changes[i], changes[i+2]
        a, b = d[i+1], d[i+2]
        total = left + right
        slopes.append((right*a + left*b)/total if total else (a+b)/2)

    t = Fraction(3, 8)
    out, area = [], Fraction(0)
    for i, w in enumerate(h):
        a, b = y[i], y[i+1]
        u, v = w*slopes[i], w*slopes[i+1]
        out.extend([
            (1+2*t)*(1-t)**2*a + t*(1-t)**2*u + (3-2*t)*t**2*b + (t-1)*t**2*v,
            (6*t*(1-t)*(b-a) + (1-t)*(1-3*t)*u + t*(3*t-2)*v) / w,
            (6*(1-2*t)*(b-a) + (6*t-4)*u + (6*t-2)*v) / w**2,
        ])
        area += w*((a+b)/2 + (u-v)/12)
    return [mp.mpf(v.numerator) / v.denominator for v in [*out, area]]


def blend_reference(grid, samples, points, degree):
    """Blend local polynomial fits after clearing all rational denominators."""
    n = len(grid)
    windows = []
    for i in range(n - degree):
        end = i + degree + 1
        powers = mp.matrix([[x**k for k in range(degree+1)] for x in grid[i:end]])
        c = list(mp.lu_solve(powers, mp.matrix(samples[i:end])))
        windows.append((c[::-1], grid[:i] + grid[end:]))
    results = []
    for t in points:
        num = den = dnum = dden = mp.mpf(0)
        for i, (c, outside) in enumerate(windows):
            value, slope = mp.polyval(c, t, derivative=True)
            # Multiply the window weight by the product over all nodes.
            # The remaining factors are regular even at a sample point.
            w, dw = (-1)**i, 0
            for x in outside:
                w, dw = w*(t-x), dw*(t-x) + w
            num += w*value
            den += w
            dnum += dw*value + w*slope
            dden += dw
        results.extend([num/den, (dnum*den - num*dden)/den**2])
    return results


def dirichlet_reference(samples):
    """Assemble the full five-point operator with spacings 2 and 1/2."""
    operator = mp.eye(9) * mp.mpf("8.5")
    for i in range(9):
        if i % 3 != 2:
            operator[i, i + 1] = operator[i + 1, i] = -4
        if i < 6:
            operator[i, i + 3] = operator[i + 3, i] = -mp.mpf("0.25")
    rhs = mp.matrix(samples)
    return {
        "poisson2": list(mp.lu_solve(operator, rhs)),
        "screened_poisson2": list(mp.lu_solve(operator + mp.eye(9) / 2, rhs)),
        "heat2": list(mp.expm(-operator / 8) * rhs),
    }


def grid_reference(inputs, samples, rhs):
    """Fit a quadratic and interpolate values on the same irregular grid."""
    grid = list(map(mp.mpf, GRID))
    powers = mp.matrix([[t**k for k in range(len(grid))] for t in grid])
    left, right = rhs[0], rhs[8]
    design = powers[:, :3]
    fit, norm = mp.qr_solve(design, mp.matrix(samples))
    # Stack lambda*I below A and solve by QR independently of the SVD.
    stacked = mp.matrix(12, 3)
    stacked[:9, :] = design
    stacked[9:, :] = mp.eye(3) / 2

    def ridge(y):
        return list(mp.qr_solve(stacked, mp.matrix([*y, 0, 0, 0]))[0])

    penalized = ridge(samples)
    results = {
        "singular_values": list(mp.svd(design, compute_uv=False)),
        "svd_fit": list(fit),
        "ridge_fit": penalized,
        "ridge_batch": [v for row in zip(penalized, ridge(rhs)) for v in row],
        "pivoted_qr_fit": [*fit, norm],
        **{f"spline_{kind}": spline_reference(kind, grid, samples, left, right)
           for kind in ("natural", "clamped", "periodic", "not_a_knot")},
        "spline_akima": akima_reference(inputs, modified=False),
        "spline_makima": akima_reference(inputs, modified=True),
    }
    # Differentiate in ordinary powers after solving the full Vandermonde system.
    c = list(mp.lu_solve(powers, mp.matrix(samples)))
    points = [grid[4], mp.mpf("0.75")]
    for degree in (0, 2, 5, 8):
        results[f"barycentric_{degree}"] = blend_reference(
            grid, samples, [grid[0], *points, grid[-1]], degree)
    for order in range(len(grid)):
        results[f"finite_difference_{order}"] = [mp.polyval(c[::-1], t) for t in points]
        c = [k*v for k, v in enumerate(c) if k]
    return results


def interpolation_reference():
    """Solve in ordinary powers of t=(x-1)/3, independently of cosine transforms."""
    results = {}
    for name, n in [("fejer_first", 16), ("clenshaw_curtis", 17)]:
        offset = mp.mpf("0.5") if name == "fejer_first" else 0
        nodes = [-mp.cospi((mp.mpf(j) + offset) / (n - 1 + 2 * offset)) for j in range(n)]
        powers = mp.matrix([[t**k for k in range(n)] for t in nodes])
        samples = mp.matrix([(j*j + 2*j) % 13 - 5 for j in range(n)])
        c = mp.lu_solve(powers, samples)
        moments = mp.matrix([mp.mpf(6) / (k+1) if k % 2 == 0 else 0 for k in range(n)])
        results[name] = list(mp.lu_solve(powers.T, moments))

        def primitive(t):
            return 3 * mp.fsum(v * t**(k+1) / (k+1) for k, v in enumerate(c))

        points = [(mp.mpf(x) - 1) / 3 for x in (-2, -0.5, 0, 1, 3.25, 4)]
        out = [primitive(1) - primitive(-1), primitive(points[4]) - primitive(points[1])]
        for t in points:
            value, slope = mp.polyval(list(reversed(list(c))), t, derivative=True)
            out.extend([value, slope / 3, 7 + primitive(t) - primitive(-1)])
        results[f"chebyshev_{name}"] = out
    return results


def l_reference(inputs):
    """Use complete character periods even when the Rust path removes Euler factors."""
    q, re, im, shift = inputs
    s = (mp.mpc(re, im) if im else mp.mpf(re)) / (1 << shift)
    if q == 1:
        gamma_r = mp.gamma(s / 2) * mp.pi**(-s / 2)
        return {
            "gamma_r": gamma_r,
            "gamma_c": 2 * mp.gamma(s) * (2 * mp.pi)**(-s),
            "completed_zeta": gamma_r * mp.zeta(s),
        }
    w = mp.expjpi(mp.mpf(2) / 3)
    period = {
        4: [0, 1, 0, -1],
        5: [0, 1, mp.j, -mp.j, -1],
        7: [0, 1, mp.conj(w), w, w, mp.conj(w), 1],
        8: [0, 1, 0, -1, 0, -1, 0, 1],
        10: [0, 1, 0, -mp.j, 0, 0, 0, mp.j, 0, -1],
    }[q]
    value = mp.dirichlet(s, period)
    x = (s + int(period[-1] == -1)) / 2
    return {
        ("complex_dirichlet_l" if im else "real_dirichlet_l"): value,
        "completed_l": (q / mp.pi)**x * mp.gamma(x) * value,
    }


def rounded_components(z, bits):
    """Round each dyadic mpmath component with the independent integer reference."""
    parts = []
    for x in (mp.re(z), mp.im(z)):
        if not mp.isfinite(x):
            raise ArithmeticError(f"nonfinite L-function reference {z}")
        mantissa, exponent = mp.frexp(x)
        parts.append(int(mp.ldexp(mantissa, mp.mp.prec)) * TWO**(exponent - mp.mp.prec))
    return [binary(x, bits, mode) for mode in BINARY for x in parts]


def reference(inputs):
    if not inputs:
        # Exact solution of y' = k(t² - y) at t=1 with y(0)=0.
        k = mp.mpf(128)
        y = 1 - 2 / k + 2 * (1 - mp.exp(-k)) / k**2
        x0, x1 = mp.mpf('0.75'), mp.mpf('-1.5')
        jac = [x1 * mp.exp(x0 * x1), x0 * mp.exp(x0 * x1)] + [mp.cos(x0 + x1)] * 2
        return {
            **interpolation_reference(),
            "brent_root": [mp.findroot(lambda x: mp.cos(x) - x, (0, 1))],
            "minimize_brent": [mp.sqrt(2)],
            "integrate_piecewise": [mp.mpf(2)],
            "integrate_gauss_kronrod": [mp.mpf(1) / 7],
            "gauss_legendre": [mp.mpf(2) / 19],
            "gauss_normal": [mp.fac2(17)],
            "gauss_beta": [mp.rf(0.25, 19) / mp.rf(1.75, 19)],
            "gauss_gamma": [mp.rf(0.5, 19)],
            # x = 1 - 2t. The Jacobi exponents sum to -1, so the
            # power of two in the change of measure cancels.
            "gauss_jacobi": [mp.fsum(mp.binomial(19, j) * (-2)**j * mp.beta(0.25 + j, 0.75)
                                     for j in range(20))],
            "gauss_laguerre": [mp.gamma(19.75)],
            "integrate_tanh_sinh": [mp.beta(mp.mpf('0.5'), mp.mpf('0.5'))],
            "automatic_jacobian": jac,
            "finite_difference_jacobian": jac,
            "lanczos": [2 + 2 * mp.cos(j * mp.pi / 7) for j in (1, 2, 3)],
            "ode_bdf2": [y],
            "ode_sdirk2": [y],
            "component_roots": [mp.sqrt(2)],
            "minimize_trust_region": [mp.root(2, 3)],
            "constrained_least_squares": [i / mp.sqrt(13) for i in (2, 3)],
        }

    if len(inputs) == 4:
        return l_reference(inputs)
    if len(inputs) != 18:
        return transform_reference(inputs)

    # The shift keeps the spectrum away from the logarithm's branch cut.
    # Inputs in both programs are exact multiples of 1/8.
    z = mp.matrix(3)
    for i in range(9):
        z[i // 3, i % 3] = mp.mpc(*inputs[2 * i:2 * i + 2]) / 8
    a = z + 4 * mp.eye(3)
    h = z + z.H
    b = mp.eye(3) + z * z.H
    hr, br = h.apply(mp.re), b.apply(mp.re)

    def flatten(matrix):
        return [matrix[i, j] for i in range(3) for j in range(3)]

    # For the generalized spectra use a general eigensolver on B^-1 H,
    # independently of the Rust Cholesky and Jacobi reduction.
    spectrum = mp.eig(b**-1 * a, right=False)
    # Independently form the dense symmetric matrix and sum each
    # cosine coefficient and correlation lag from its definition.
    x = [mp.mpf(v) / 8 for v in inputs[:9]]
    y = [mp.mpf(v) / 8 for v in inputs[9:17]]
    tri = mp.diag(x)
    for j, entry in enumerate(y):
        tri[j, j+1] = tri[j+1, j] = entry
    n, m = len(x), len(y)
    system = mp.diag([v + 2 for v in x])
    for i in range(m):
        system[i+1, i], system[i, i+1] = y[i], y[m-1-i]
    rhs = mp.matrix([mp.mpf(v) / 8 for v in inputs[9:]])
    # The diagonal shift keeps these small designs well conditioned.
    # Check the complex SVD fits independently by solving normal equations.
    design, data = a[:, :2], a[:, 2]
    normal, projected = design.H * design, design.H * data
    wide_inverse = design * normal**-1
    values = list(mp.svd(a, compute_uv=False))
    return {
        "tridiagonal_solve": list(mp.lu_solve(system, rhs)),
        "tridiagonal_transpose": list(mp.lu_solve(system.T, rhs)),
        "tridiagonal_determinant": [mp.det(system)],
        **dirichlet_reference(x),
        **grid_reference(inputs[:9], x, rhs),
        "tridiagonal_eigenvalues": list(mp.eigsy(tri, eigvals_only=True)),
        "dct": [mp.fsum(v * mp.cos(mp.pi * (j + 0.5) * k / n) for j, v in enumerate(x))
                for k in range(n)],
        "idct": [(2 * mp.fsum(v * mp.cos(mp.pi * (j + 0.5) * k / m)
                               for k, v in enumerate(y)) - y[0]) / m
                 for j in range(m)],
        "correlate_real": [mp.fsum(x[j + lag] * v for j, v in enumerate(y)
                                    if 0 <= j + lag < n) for lag in range(1 - m, n)],
        "complex_gram": flatten(a.H * a),
        "complex_qr_product": flatten(a),
        "complex_qr_orthogonality": flatten(mp.eye(3)),
        "svd_complex": values,
        "values_complex": values,
        "condition_complex": [values[0] / values[-1]],
        "complex_row_gram": flatten(a * a.H),
        "complex_fit": list(mp.lu_solve(normal, projected)),
        "complex_ridge": list(mp.lu_solve(normal + mp.eye(2) / 4, projected)),
        "complex_pinv": [wide_inverse[i, j] for i in range(3) for j in range(2)],
        "complex_cholesky_solve": list(mp.lu_solve(b, a[0, :].T)),
        "complex_matrix_exp": flatten(mp.expm(a)),
        "complex_matrix_sqrt": flatten(mp.sqrtm(a)),
        "complex_matrix_log": flatten(mp.logm(a)),
        "hermitian_eigen": list(mp.eighe(h, eigvals_only=True)),
        "generalized_hermitian_eigen": sorted(mp.eig(b**-1 * h, right=False), key=mp.re),
        "complex_generalized_eigen": spectrum,
        "complex_generalized_schur": spectrum,
        "generalized_symmetric_eigen": sorted(mp.eig(br**-1 * hr, right=False), key=mp.re),
        "sparse_refinement": list(mp.lu_solve(br, mp.matrix([1, -2, 3]))),
    }


def error(name, actual, expected):
    """Max entry error relative to max(1, largest reference magnitude)."""
    if len(actual) != len(expected) or not all(map(mp.isfinite, (*actual, *expected))):
        raise ArithmeticError(f"invalid {name} output")

    def distance(values):
        return max(abs(x - y) for x, y in zip(values, expected))

    # General eigenvalues can be returned in any order. The fixed 3x3
    # test shape keeps exhaustive matching inexpensive.
    diff = (min(map(distance, permutations(actual)))
            if name in ("complex_generalized_eigen", "complex_generalized_schur")
            else distance(actual))
    return diff / max(1, max(map(abs, expected)))


def compare(case, request, results):
    bits, *inputs = request
    with mp.workprec(bits + 80):
        check = reference(inputs)
    with mp.workprec(bits + 160):
        expected = reference(inputs)
        if expected.keys() != results.keys():
            raise ValueError(f"case {case} missing or extra results: {expected.keys() ^ results.keys()}")
        for name, target in expected.items():
            if len(inputs) == 4:
                rounded = rounded_components(target, bits)
                if rounded != rounded_components(check[name], bits):
                    raise ArithmeticError(f"unstable rounded reference for case {case} {name}")
                actual = results[name]
                if len(actual) != len(rounded):
                    raise ValueError(f"invalid result length for case {case} {name}")
                failed = [mode for i, mode in enumerate(BINARY)
                          if actual[2*i:2*i+2] != rounded[2*i:2*i+2]]
                delta = max(abs(x-y) for x, y in zip(actual, rounded)) / max(1, *map(abs, rounded))
                yield {
                    "case": case, "name": name, "precision": bits, "required_bits": None,
                    "scaled_error": mp.nstr(mp.mpf(delta.numerator) / delta.denominator, 12),
                    "mismatched_modes": failed, "passed": not failed,
                }
                continue
            if error(name, check[name], target) > mp.ldexp(1, -bits - 32):
                raise ArithmeticError(f"unstable reference for case {case} {name}")
            values = [mp.mpf(v.numerator) / v.denominator for v in results[name]]
            if name.startswith("complex_"):
                if len(values) % 2:
                    raise ValueError(f"unpaired complex value in {name}")
                values = [mp.mpc(x, y) for x, y in zip(values[::2], values[1::2])]
            observed = error(name, values, target)
            # ODE integration uses absolute tolerance 2^-18 regardless
            # of output precision. The scalar solvers, quadrature and
            # optimization routines use absolute tolerance 2^(8-bits).
            if name.startswith("ode_"):
                required = 15
            elif name in ("minimize_trust_region", "constrained_least_squares",
                          "brent_root", "minimize_brent", "integrate_gauss_kronrod",
                          "integrate_piecewise", "integrate_tanh_sinh"):
                required = bits - 10
            else:
                required = bits - 4
            yield {
                "case": case, "name": name, "precision": bits, "required_bits": required,
                "scaled_error": mp.nstr(observed, 12),
                "passed": bool(observed <= mp.ldexp(1, -required)),
            }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bits", nargs="+", type=int, default=[53, 113, 256])
    parser.add_argument("--cases", type=int, default=3, help="random matrices per precision")
    parser.add_argument("--seed", type=int, default=76081)
    parser.add_argument("--json", type=Path, help="write per-case errors and inputs")
    args = parser.parse_args()
    if any(not 32 <= p <= 1024 for p in args.bits) or not 1 <= args.cases <= 100:
        parser.error("choose 32..1024 bits and 1..100 cases")
    rng = random.Random(args.seed)
    samples = [[]] + [[rng.randint(-4, 4) for _ in range(18)] for _ in range(args.cases)]
    requests = [[p, *sample] for p in args.bits for sample in samples]
    # Append new samples after the existing corpus to keep its seed and case IDs.
    # The two prime axes use odd radices on different passes. The real
    # transform packs 210 samples into an odd length of 3 * 5 * 7.
    transforms = []
    for _ in range(args.cases):
        for rows, cols in [(6, 10), (5, 11), (13, 3)]:
            data = [rng.randint(-32, 32) for _ in range(2 * rows * cols)]
            transforms.append([2, rows, cols, *data])
        transforms.append([1, *(rng.randint(-32, 32) for _ in range(2 * 210))])
    # An even length that uses a radix-23 stage after packing.
    transforms.extend([1, *(rng.randint(-32, 32) for _ in range(2 * 46))]
                      for _ in range(args.cases))
    # Exercise every new odd radix and keep a non-smooth length for Bluestein.
    # Lengths 296 and 366 combine a short Bluestein kernel with small radices.
    for n in (22, 26, 34, 38, 58, 62, 74, 296, 366):
        transforms.append([1, *(rng.randint(-32, 32) for _ in range(2*n))])
    for n, m in [(2, 7), (7, 2), (11, 16), (16, 11), (22, 37), (37, 22)]:
        transforms.append([3, n, m, *(rng.randint(-32, 32) for _ in range(4*n))])
    requests.extend([p, *sample] for p in args.bits for sample in transforms)
    requests.extend([p, *sample] for p in args.bits for sample in L_INPUTS)
    print(f"mpmath {mp.__version__}  seed {args.seed}  matrices per precision {args.cases}")
    results = run(requests)
    rows = [row for case, request in enumerate(requests)
            for row in compare(case, request, results[case])]
    if args.json:
        args.json.write_text(json.dumps({
            "mpmath": mp.__version__, "seed": args.seed, "requests": requests, "results": rows,
        }, indent=2) + "\n")
    print("bits   solver                           worst scaled error  limit     case")
    groups = {}
    for row in rows:
        groups.setdefault((row["precision"], row["name"]), []).append(row)
    for (bits, name), group in sorted(groups.items()):
        worst = max(group, key=lambda r: mp.mpf(r["scaled_error"]))
        mark = "" if all(r["passed"] for r in group) else " FAIL"
        limit = "exact" if worst["required_bits"] is None else f"2^-{worst['required_bits']}"
        print(f"{bits:4}   {name:31} {worst['scaled_error']:>19}  "
              f"{limit:<9} {worst['case']:4}{mark}")
    failures = sum(not row["passed"] for row in rows)
    print(f"{len(rows)} comparisons, {failures} failures")
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
