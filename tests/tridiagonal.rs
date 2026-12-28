//! Spectra, orthogonality and residuals for symmetric tridiagonal problems.
#![cfg(feature = "linalg")]
use puremp::{
    Error, Float, Int, Matrix, RoundingMode::Nearest, symmetric_eigen, tridiagonal_eigen,
    tridiagonal_eigenvalues,
};

fn num(x: i32) -> Float {
    Float::from_int(&Int::from(x), 160, Nearest)
}

fn validate(d: &[Float], e: &[Float], p: u64) {
    let n = d.len();
    let mut a = Matrix::filled(num(0), n, n);
    for i in 0..n {
        a.set(i, i, d[i].clone());
        if i != 0 {
            a.set(i, i - 1, e[i - 1].clone());
            a.set(i - 1, i, e[i - 1].clone());
        }
    }
    let r = tridiagonal_eigen(d, e, p, 64).unwrap();
    assert_eq!(r.values, tridiagonal_eigenvalues(d, e, p, 64).unwrap());
    let tol = num(1).ldexp(8 - p as i64);
    let reference = symmetric_eigen(&a, p + 16, 64).unwrap();
    let q = &r.vectors;
    let gram = q.transpose().checked_mul(q, p + 16, Nearest).unwrap();
    let aq = a.checked_mul(q, p + 16, Nearest).unwrap();
    for j in 0..n {
        let v = &r.values[j];
        assert_eq!(v.precision(), p);
        assert!((v - &reference.values[j]).abs() < tol);
        for i in 0..n {
            assert_eq!(q.get(i, j).precision(), p);
            assert!((gram.get(i, j) - num(i32::from(i == j))).abs() < tol);
            assert!((aq.get(i, j) - q.get(i, j) * v).abs() < tol);
        }
    }
}

#[test]
fn spectra_match_independent_dense_jacobi() {
    for n in 1..=9 {
        let d: Vec<_> = (0..n).map(|i| num((17 * i + n) % 11 - 5)).collect();
        let e: Vec<_> = (1..n).map(|i| num((5 * i + n) % 7 - 3)).collect();
        validate(&d, &e, 97);
    }
    validate(&[3, 3, 3, 3].map(num), &[-2, 0, 2].map(num), 256);
    validate(&[0, 0, 0, 0, 0].map(num), &[1, -1, 1, -1].map(num), 128);
}

#[test]
fn path_spectrum_at_multiple_precisions() {
    for (n, p) in [(3, 53), (10, 127), (15, 301)] {
        let values =
            tridiagonal_eigenvalues(&vec![num(2); n], &vec![num(-1); n - 1], p, 32).unwrap();
        for (j, x) in values.iter().enumerate() {
            let t = num((j + 1) as i32).div(&num((n + 1) as i32), p + 24, Nearest);
            let y = num(2).sub(&t.cospi(p + 24, Nearest).ldexp(1), p + 24, Nearest);
            assert_eq!(x, &y.round(p, Nearest));
        }
    }
}

#[test]
fn disconnected_scales_and_exact_deflation() {
    let d = [
        num(2).ldexp(10000),
        num(2).ldexp(10000),
        num(2).ldexp(-10000),
        num(2).ldexp(-10000),
    ];
    let e = [num(-1).ldexp(10000), num(0), num(1).ldexp(-10000)];
    let expect = [
        num(1).ldexp(-10000),
        num(3).ldexp(-10000),
        num(1).ldexp(10000),
        num(3).ldexp(10000),
    ];
    assert_eq!(tridiagonal_eigenvalues(&d, &e, 160, 1).unwrap(), expect);
    assert_eq!(
        tridiagonal_eigenvalues(&d, &e, 160, 0),
        Err(Error::NoConvergence)
    );
    assert_eq!(
        tridiagonal_eigenvalues(&[3, -1, 3].map(num), &[0, 0].map(num), 80, 0).unwrap(),
        [-1, 3, 3].map(num)
    );
}

#[test]
fn empty_and_invalid_inputs() {
    let r = tridiagonal_eigen(&[], &[], 53, 0).unwrap();
    assert!(r.values.is_empty());
    assert_eq!(r.vectors.rows(), 0);
    assert_eq!(
        tridiagonal_eigen(&[num(0)], &[num(0)], 53, 10),
        Err(Error::Domain)
    );
    assert_eq!(tridiagonal_eigen(&[num(0)], &[], 0, 10), Err(Error::Domain));
    assert_eq!(
        tridiagonal_eigen(&[num(0)], &[], u64::MAX, 10),
        Err(Error::Overflow)
    );
    assert_eq!(
        tridiagonal_eigenvalues(&[Float::nan(32)], &[], 53, 10),
        Err(Error::Domain)
    );
    assert_eq!(
        tridiagonal_eigenvalues(&[num(1).ldexp(1i64 << 60)], &[], 53, 10),
        Err(Error::Overflow)
    );
}
