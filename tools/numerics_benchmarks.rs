//! Paired numerical workloads for tools/benchmarks.py --numerics.
//! Keep both revisions on exactly the same inputs and public APIs.
use puremp::{
    ChebyshevSeries, Complex, CubicSpline, Float, GaussRule, Int, Matrix, Rational, Ring,
    RoundingMode::{Nearest, TowardNegative as Down, TowardPositive as Up},
    SparseMatrix, Taylor, condition_number, convolve_real, dct, integrate_tanh_sinh, lanczos,
    linalg::{complex_qr, complex_svd},
    logistic_regression, lu, qr, rfft, svd,
};
use std::hint::black_box;
mod benchmark_measure;
use benchmark_measure::measure;

fn main() {
    reductions();
    signals();
    hyperbolic();
    series();
    interpolation();
    regression();
    factor();
    tall_factors();
    spectrum();
    complex_factors();
}

// Keep the number of occupied bits independent of storage precision.
// Both kinds of input use the same reduction kernels.
fn reductions() {
    for p in [53, 128, 256, 1024, 4096] {
        let n = if p <= 1024 { 2048 } else { 256 };
        let f = |v: i64| Float::from_int(&Int::from(v), p, Nearest);
        for kind in ["integer", "dense"] {
            let column = |stride: i64, modulus: i64| {
                (0..n)
                    .map(|i| {
                        let x = f(i * stride % modulus - modulus / 2);
                        if kind == "dense" { &x / &f(1009) } else { x }
                    })
                    .collect::<Vec<_>>()
            };
            let (x, y) = (column(157, 587), column(181, 233));
            let run = || Float::checked_dot(black_box(&x), black_box(&y), p, Nearest).unwrap();
            // The width of the reference products is twice the input precision.
            let products: Vec<_> = x
                .iter()
                .zip(&y)
                .map(|(a, b)| a.mul(b, 2 * p, Nearest))
                .collect();
            assert_eq!(run(), Float::checked_sum(&products, p, Nearest).unwrap());
            measure(&format!("dot, {kind}, n={n}, {p} bits"), run);
            let sigma = || puremp::stats::std_dev(black_box(&x), p).unwrap();
            assert!(sigma() > f(0));
            measure(
                &format!("standard deviation, {kind}, n={n}, {p} bits"),
                sigma,
            );
        }
    }
}

fn signals() {
    let p = 128;
    let f = |x: i32| Float::from_f64(f64::from(x), p, Nearest);
    let samples = |n, m: i32| (0..n).map(|j| f(j % m - m / 2)).collect::<Vec<_>>();
    let (a, b) = (samples(2048, 23), samples(2048, 31));
    // 286 packs 11 × 13 values. 514 and 1022 have prime factors above 31.
    for n in [2048, 1536, 514, 286, 296, 1184, 1922] {
        let input = &a[..n];
        let run = || rfft(black_box(input), p).unwrap();
        let bins = run();
        assert_eq!(bins.len(), n / 2 + 1);
        assert_eq!(bins[0].re, Float::sum(input, p, Nearest));
        assert!(bins[0].im.is_zero());
        measure(&format!("{n}-point real FFT, 128 bits"), run);
    }
    let input = &a[..1022];
    let cosines = || dct(black_box(input), p).unwrap();
    let coeffs = cosines();
    assert_eq!(coeffs.len(), input.len());
    assert_eq!(coeffs[0], Float::sum(input, p, Nearest));
    measure("1022-point DCT-II, 128 bits", cosines);
    for (name, other) in [("real convolution", &b), ("real self-convolution", &a)] {
        let product = convolve_real(&a, other, p).unwrap();
        assert_eq!(product.len(), 4095);
        let reversed: Vec<_> = other.iter().rev().cloned().collect();
        assert_eq!(product[2047], Float::dot(&a, &reversed, p, Nearest));
        measure(&format!("{name}, 2048 by 2048, 128 bits"), || {
            convolve_real(black_box(&a), black_box(other), p).unwrap()
        });
    }
    for (n, taps) in [(4096, 23), (8192, 600)] {
        let (a, b) = (samples(n, 23), samples(taps, 31));
        let run = || convolve_real(black_box(&a), black_box(&b), p).unwrap();
        let product = run();
        assert_eq!(product.len(), a.len() + b.len() - 1);
        // Compare the two edges and three full-width windows against
        // an exact sum of products, allowing FFT roundoff at zeros.
        let reversed: Vec<_> = b.iter().rev().cloned().collect();
        let tol = f(1).ldexp(-100);
        assert!((&product[0] - &a[0] * &b[0]).abs() < tol);
        assert!((product.last().unwrap() - a.last().unwrap() * b.last().unwrap()).abs() < tol);
        for start in [0, a.len() / 2, a.len() - b.len()] {
            let end = start + b.len();
            let reference = Float::dot(&a[start..end], &reversed, p, Nearest);
            assert!((&product[end - 1] - reference).abs() < tol);
        }
        measure(&format!("real convolution, {n} by {taps}, 128 bits"), run);
    }
}

fn hyperbolic() {
    let p = 4096;
    let x = Float::from_int_exp(&Int::from(-37), -22, p, Nearest);
    let run = || black_box(&x).sinh(p, Nearest);
    // Enclose (exp(x) - exp(-x))/2 at extra precision to allow for
    // cancellation. Both endpoints must round to the measured value.
    let w = p + 96;
    let bound = |mode, opposite| {
        x.exp(w, mode)
            .sub(&x.neg().exp(w, opposite), w, mode)
            .ldexp(-1)
            .round(p, Nearest)
    };
    let value = run();
    assert_eq!(value, bound(Down, Up));
    assert_eq!(value, bound(Up, Down));
    measure("sinh of -37 × 2^-22, 4096 bits", run);
}

fn series() {
    // The truncated geometric series G has G(tG(t)) = 1 + t/(1-2t).
    let n = 128;
    let geom = Taylor::new(vec![Rational::ONE; n + 1]);
    let mut inner = vec![Rational::ONE; n + 1];
    inner[0] = Rational::ZERO;
    let inner = Taylor::new(inner);
    assert_eq!(geom.mul(&geom).coefficients()[n], Rational::from(129));
    assert_eq!(
        geom.compose(&inner).unwrap().coefficients()[n],
        Rational::from(2).pow(127)
    );
    measure("rational series product, order 128", || {
        black_box(&geom).mul(&geom)
    });
    measure("rational composition, order 128", || {
        black_box(&geom).compose(&inner).unwrap()
    });
    let convert = |x: &Taylor<Rational>| {
        Taylor::new(
            x.coefficients()
                .iter()
                .map(|v| Float::from_rational(v, 128, Nearest))
                .collect(),
        )
    };
    let (outer, inner) = (convert(&geom), convert(&inner));
    assert_eq!(
        outer.compose(&inner).unwrap().coefficients()[n],
        Float::from_f64(1., 128, Nearest).ldexp(127)
    );
    measure("float composition, order 128, 128 bits", || {
        black_box(&outer).compose(&inner).unwrap()
    });
    let x = Taylor::variable(Rational::ONE, 256);
    let y = x.sqrt().unwrap();
    assert_eq!(y.mul(&y), x);
    measure("rational sqrt(1+t), order 256", || {
        black_box(&x).sqrt().unwrap()
    });
    let t = Taylor::variable(Rational::ZERO, 256);
    let quadratic = &t - &t.pow(2);
    let catalan = Rational::new(Int::binomial(510, 255), Int::from(256));
    assert_eq!(quadratic.revert().unwrap().coefficients()[256], catalan);
    measure("rational reversion of t-t², order 256", || {
        black_box(&quadratic).revert().unwrap()
    });

    // 1/(1-t-t²) generates the Fibonacci numbers starting with 1, 1.
    let geom = Taylor::new(vec![Rational::ONE; 257]);
    let inner = &t + &t.pow(2);
    let expected = (0..256).fold((Int::ONE, Int::ONE), |(a, b), _| (b.clone(), a + b));
    assert_eq!(
        geom.compose(&inner).unwrap().coefficients()[256],
        Rational::from(expected.0)
    );
    measure("rational composition with t+t², order 256", || {
        black_box(&geom).compose(&inner).unwrap()
    });

    let dense = Taylor::new(
        (0..=512)
            .map(|i| {
                Rational::from(if i == 0 {
                    3
                } else {
                    (i * i + 5 * i + 7) % 31 - 16
                })
            })
            .collect(),
    );
    assert_eq!(dense.mul(&dense.checked_recip().unwrap()), dense.one());
    measure("dense rational reciprocal, order 512", || {
        black_box(&dense).checked_recip().unwrap()
    });
    let exponent = Taylor::new(
        (0..=256)
            .map(|i| {
                Rational::from(if i == 0 {
                    0
                } else {
                    (i * i + 3 * i + 22) % 29 - 13
                })
            })
            .collect(),
    );
    assert_eq!(exponent.exp().unwrap().ln().unwrap(), exponent);
    measure("dense rational exponential, order 256", || {
        black_box(&exponent).exp().unwrap()
    });
}

fn interpolation() {
    let p = 128;
    let f = |x| Float::from_f64(x, p, Nearest);
    let (a, b) = (f(-1.), f(1.));
    let second = f(2.) / f(3.);
    let legendre = || GaussRule::legendre(black_box(48), p).unwrap();
    assert_eq!(legendre().integrate(|x| x * x).unwrap(), second);
    measure("48-point Gauss-Legendre setup, 128 bits", legendre);
    let chebyshev = || GaussRule::chebyshev_first(black_box(512), p).unwrap();
    assert_eq!(
        chebyshev().integrate(|x| x * x).unwrap(),
        Float::pi(p, Nearest).ldexp(-1)
    );
    measure("512-point Gauss-Chebyshev setup, 128 bits", chebyshev);
    let (zero, tol) = (f(0.), b.ldexp(-116));
    let tanh_sinh = || integrate_tanh_sinh(|x| x * x, &zero, &b, p, black_box(&tol), 2048).unwrap();
    assert!((tanh_sinh().value - &b / f(3.)).abs() < tol);
    measure("tanh-sinh integral of x² on [0, 1], 128 bits", tanh_sinh);
    let fit = || ChebyshevSeries::interpolate(black_box(512), &a, &b, p, |x| x * x).unwrap();
    assert_eq!(fit().integral().unwrap(), second);
    measure("512-point Chebyshev interpolation, 128 bits", fit);

    // A clamped spline with exact endpoint derivatives reproduces x³.
    let knots: Vec<_> = (0..=1024).map(|i| f(f64::from(i)).ldexp(-10)).collect();
    let values: Vec<_> = knots.iter().map(|x| x * x * x).collect();
    let spline = CubicSpline::clamped(&knots, &values, &f(0.), &f(3.), p).unwrap();
    let integral = || {
        black_box(&spline)
            .integral(&knots[0], &knots[1024])
            .unwrap()
    };
    assert_eq!(integral(), f(0.25));
    measure("full spline integral, 1024 pieces, 128 bits", integral);
}

fn regression() {
    let p = 128;
    let f = |x| Float::from_f64(x, p, Nearest);
    // Four groups of 128 observations. The empirical logits are
    // ±ln(7) and ±ln(3), exactly representable by a linear predictor.
    let mut rows = Vec::new();
    let mut outcomes = Vec::new();
    for (x, y, wins) in [(1., 1., 112), (1., -1., 96), (-1., 1., 32), (-1., -1., 16)] {
        for i in 0..128 {
            rows.extend([f(x), f(y)]);
            outcomes.push(f(if i < wins { 1. } else { 0. }));
        }
    }
    let design = Matrix::new(512, 2, rows);
    let fit = || logistic_regression(black_box(&design), &outcomes, p, 32).unwrap();
    let model = fit();
    let tol = f(1.).ldexp(-116);
    for (j, rate) in [0.875, 0.75, 0.25, 0.125].into_iter().enumerate() {
        let row = &design.as_slice()[256 * j..][..2];
        assert!((model.predict(row, p).unwrap() - f(rate)).abs() < tol);
    }
    measure(
        "logistic fit, 512 observations in four groups, 128 bits",
        fit,
    );
}

fn factor() {
    let n = 96usize;
    let p = 128;
    let f = |x| Float::from_f64(x, p, Nearest);
    let a = Matrix::new(
        n,
        n,
        (0..n * n)
            .map(|i| {
                f(match (i / n).abs_diff(i % n) {
                    0 => 2.,
                    1 => -1.,
                    _ => 0.,
                })
            })
            .collect(),
    );
    let mut rhs = vec![f(0.); n];
    rhs[0] = f(1.);
    rhs[n - 1] = f(1.);
    let solve = || {
        lu(black_box(&a), p)
            .unwrap()
            .solve(black_box(&rhs), p)
            .unwrap()
    };
    let tolerance = f(1.).ldexp(-116);
    assert!(solve().iter().all(|v| (v - f(1.)).abs() < tolerance));
    measure("dense LU and solve, tridiagonal order 96, 128 bits", solve);
}

fn tall_factors() {
    let p = 112;
    let f = |x| Float::from_int(&Int::from(x), p, Nearest);
    let matrix = |m, n| {
        Matrix::new(
            m,
            n,
            (0..m * n)
                .map(|k| {
                    let (i, j) = (k / n, k % n);
                    let x = (37 * i + 53 * j + 11 * i * j + 17 * j * j + 3 * i * i) % 127;
                    f(x as i64 - 63 + if i == j { 211 } else { 0 })
                })
                .collect(),
        )
    };
    let n = 16;
    let a = matrix(256, n);
    let run = || qr(black_box(&a), p).unwrap();
    let factors = run();
    let tol = f(1).ldexp(-96);
    let check = |actual: &Matrix<Float>, expected: &Matrix<Float>| {
        assert_eq!(
            (actual.rows(), actual.cols()),
            (expected.rows(), expected.cols())
        );
        for (x, y) in actual.as_slice().iter().zip(expected.as_slice()) {
            assert!((x - y).abs() < tol);
        }
    };
    check(&factors.q.mul(&factors.r), &a);
    check(
        &factors.q.transpose().mul(&factors.q),
        &Matrix::identity_like(&f(1), n),
    );
    measure("real QR, 256 by 16, 112 bits", run);

    let a = matrix(64, 8);
    let run = || svd(black_box(&a), p, 64).unwrap();
    let factors = run();
    let values = &factors.singular_values;
    assert_eq!(values.len(), 8);
    assert!(values.windows(2).all(|pair| pair[0] >= pair[1]));
    assert!(values[7] > f(0));
    let mut scaled = factors.u;
    for row in scaled.as_mut_slice().chunks_exact_mut(8) {
        for (x, s) in row.iter_mut().zip(values) {
            *x = &*x * s;
        }
    }
    check(&scaled.mul(&factors.vt), &a);
    measure("real SVD, 64 by 8, 112 bits", run);
    let condition = || condition_number(black_box(&a), p, 64).unwrap();
    assert!((condition() - &values[0] / &values[7]).abs() < tol);
    measure("spectral condition number, 64 by 8, 112 bits", condition);
}

fn spectrum() {
    let p = 112;
    let f = |x| Float::from_f64(x, p, Nearest);
    let n = 32;
    let mut entries = vec![];
    for i in 0..n {
        entries.push((i, i, f(2.)));
        if i > 0 {
            entries.extend([(i - 1, i, f(-1.)), (i, i - 1, f(-1.))]);
        }
    }
    let a = SparseMatrix::new(n, n, entries);
    let mut seed = vec![f(0.); n];
    seed[0] = f(1.);
    let tol = f(1.).ldexp(-90);
    let solve = || lanczos(black_box(&a), &seed, 3, p, &tol, n).unwrap();
    let solution = solve();
    assert_eq!(solution.values.len(), 3);
    for (j, value) in solution.values.iter().enumerate() {
        let angle = f((j + 1) as f64) / f((n + 1) as f64);
        let expected = f(2.) + angle.cospi(p, Nearest).ldexp(1);
        assert!((value - expected).abs() < tol);
    }
    measure("sparse Lanczos, order 32, 112 bits", solve);
}

fn complex_factors() {
    for p in [53, 128] {
        let f = |i: usize| Float::from_f64((i % 251) as f64 / 128. - 1., p, Nearest);
        let a = Matrix::from_fn(16, 10, |i, j| {
            let k = i * 10 + j;
            Complex::new(f(k * 37 + k * k), f(k * 81 + 3 * k * k))
        });
        let qr = || complex_qr(black_box(&a), p).unwrap();
        let svd = || complex_svd(black_box(&a), p, 128).unwrap();
        let q = qr();
        let s = svd();
        let check = |prod: Matrix<Complex<Float>>| {
            assert!(
                prod.sub(&a)
                    .as_slice()
                    .iter()
                    .all(|z| z.abs() < Float::from_f64(1.0, p, Nearest).ldexp(14 - p as i32))
            );
        };
        check(q.q.mul(&q.r));
        let scaled = Matrix::from_fn(16, 10, |i, j| {
            s.u.get(i, j)
                .mul(&Complex::new(s.singular_values[j].clone(), Float::zero(p)))
        });
        check(scaled.mul(&s.vh));
        measure(&format!("complex QR, 16 by 10, {p} bits"), qr);
        measure(&format!("complex SVD, 16 by 10, {p} bits"), svd);
    }
}
