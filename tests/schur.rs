//! Real Schur reconstruction and general eigenvalues.
#![cfg(feature = "linalg")]
use puremp::{Error, Float, Int, Matrix, RoundingMode::Nearest, linalg::schur};
const P: u64 = 128;
fn f(x: i32) -> Float {
    Float::from_int(&Int::from(x), P, Nearest)
}
fn pow(k: i64) -> Float {
    Float::from_int_exp(&Int::ONE, k, P, Nearest)
}
fn a(n: usize, v: &[i32]) -> Matrix<Float> {
    Matrix::new(n, n, v.iter().copied().map(f).collect())
}
fn check(a: &Matrix<Float>) {
    let s = schur(a, P, 300).unwrap();
    let n = a.rows();
    let tol = pow(-100);
    for i in 0..n {
        for j in 0..i.saturating_sub(1) {
            assert!(s.t.get(i, j).is_zero());
        }
        if i > 1 {
            assert!(s.t.get(i, i - 1).is_zero() || s.t.get(i - 1, i - 2).is_zero());
        }
    }
    let qt = s.q.transpose();
    let err = s.q.mul(&s.t).mul(&qt).sub(a);
    let orth = qt.mul(&s.q).sub(&Matrix::identity_like(&f(1), n));
    for x in err.as_slice().iter().chain(orth.as_slice()) {
        assert!(x.abs() < tol, "reconstruction or orthogonality error {x}");
    }
}

#[test]
fn small_and_dense_matrices() {
    check(&a(0, &[]));
    check(&a(1, &[7]));
    check(&a(2, &[1, 4, -1, 5]));
    check(&a(3, &[0, 0, 1, 1, 0, 0, 0, 1, 0]));
    check(&a(4, &[0, 0, 0, -1, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0]));
    let mut seed = 17u64;
    for n in 2..=8 {
        let data = (0..n * n)
            .map(|_| {
                seed ^= seed << 13;
                seed ^= seed >> 7;
                seed ^= seed << 17;
                (seed % 23) as i32 - 11
            })
            .collect::<Vec<_>>();
        check(&a(n, &data));
    }
}

#[cfg(feature = "complex")]
#[test]
fn spectrum_and_scale_separation() {
    use puremp::linalg::eigenvalues;
    let c = a(3, &[0, 0, 6, 1, 0, -11, 0, 1, 6]);
    let mut roots = eigenvalues(&c, P, 80).unwrap();
    roots.sort_by(|x, y| x.re.partial_cmp(&y.re).unwrap());
    for (z, t) in roots.into_iter().zip([1, 2, 3]) {
        assert!(z.im.is_zero());
        assert!((z.re - f(t)).abs() < pow(-100));
    }
    let skew = Matrix::new(2, 2, vec![f(1), -pow(5000), pow(-5000), f(1)]);
    let roots = eigenvalues(&skew, P, 0).unwrap();
    assert_eq!((&roots[0].re, &roots[0].im), (&f(1), &f(1)));
    assert_eq!(roots[0].conj(), roots[1]);
    let real = Matrix::new(2, 2, vec![pow(5000), f(1), f(1), pow(-4999)]);
    let roots = eigenvalues(&real, P, 0).unwrap();
    assert_eq!(roots[0].re, pow(5000));
    assert_eq!(roots[1].re, pow(-5000));
}

#[test]
fn validation_and_budget() {
    let c = a(3, &[0, 0, 6, 1, 0, -11, 0, 1, 6]);
    assert_eq!(schur(&c, P, 0), Err(Error::NoConvergence));
    assert_eq!(schur(&c, 0, 10), Err(Error::Domain));
    assert_eq!(
        schur(&Matrix::filled(f(0), 2, 3), P, 10),
        Err(Error::Domain)
    );
    assert_eq!(
        schur(&Matrix::filled(Float::nan(P), 2, 2), P, 10),
        Err(Error::Domain)
    );
}
