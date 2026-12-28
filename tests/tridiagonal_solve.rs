//! Compact pivoted solves against exact rational elimination.
#![cfg(any(feature = "linalg", feature = "numerics"))]
use puremp::{Error, Float, RoundingMode::Nearest, tridiagonal_lu};

fn f(x: i32) -> Float {
    Float::from_f64(f64::from(x), 80, Nearest)
}

#[cfg(feature = "linalg")]
#[test]
fn exact_reference_with_arbitrary_pivots() {
    use puremp::{Matrix, Rational};
    let mut state = 1729u32;
    let mut sample = || {
        state = state.wrapping_mul(1664525).wrapping_add(1013904223);
        (state >> 24) as i32 % 9 - 4
    };
    for n in 1usize..=10 {
        for _ in 0..48 {
            let mut entries = vec![Rational::ZERO; n * n];
            let mut l = vec![];
            let mut d = vec![];
            let mut u = vec![];
            for i in 0..n {
                let z = sample();
                d.push(f(z));
                entries[i * n + i] = Rational::from(i64::from(z));
                if i > 0 {
                    let (a, b) = (sample(), sample());
                    l.push(f(a));
                    u.push(f(b));
                    entries[i * n + i - 1] = Rational::from(i64::from(a));
                    entries[(i - 1) * n + i] = Rational::from(i64::from(b));
                }
            }
            let m = Matrix::new(n, n, entries);
            let det = m.determinant();
            let factors = tridiagonal_lu(&l, &d, &u, 127);
            if det == Rational::ZERO {
                assert_eq!(factors, Err(Error::Domain), "{m:?}");
                continue;
            }
            let factors = factors.unwrap();
            assert_eq!(
                factors.determinant().unwrap(),
                Float::from_rational(&det, 127, Nearest)
            );
            let rhs: Vec<_> = (0..n)
                .map(|_| Rational::from(i64::from(sample())))
                .collect();
            let b: Vec<_> = rhs
                .iter()
                .map(|v| Float::from_rational(v, 80, Nearest))
                .collect();
            for (system, sol) in [
                (m.clone(), factors.solve(&b)),
                (m.transpose(), factors.solve_transpose(&b)),
            ] {
                let expected = system.solve(&rhs).unwrap();
                for (x, y) in sol.unwrap().iter().zip(expected) {
                    assert_eq!(x.precision(), 127);
                    let y = Float::from_rational(&y, 180, Nearest);
                    assert!((x - &y).abs() <= (y.abs() + f(1)).ldexp(-126), "{system:?}");
                }
            }
        }
    }
}

#[test]
fn singular_and_almost_singular() {
    // 1/3 rounds, so elimination alone can leave a spurious pivot.
    assert_eq!(
        tridiagonal_lu(&[f(1)], &[f(3), f(2)], &[f(6)], 100),
        Err(Error::Domain)
    );
    let tiny = f(1).ldexp(-500);
    let a = f(2).add(&tiny, 512, Nearest);
    let lu = tridiagonal_lu(&[f(1)], &[f(3), a], &[f(6)], 512).unwrap();
    let x = lu.solve(&[f(0), tiny.clone()]).unwrap();
    assert_eq!(x, [f(-2), f(1)]);
    assert_eq!(lu.determinant().unwrap(), f(3) * tiny);
}

#[test]
fn determinant_can_recover_after_a_large_partial_product() {
    let shift = 1i64 << 58;
    let band = vec![f(0); 79];
    for exponent in [shift, -shift] {
        let mut diag = vec![f(1).ldexp(exponent); 80];
        assert_eq!(
            tridiagonal_lu(&band, &diag, &band, 96)
                .unwrap()
                .determinant(),
            Err(Error::Overflow)
        );
        diag[40..].fill(f(1).ldexp(-exponent));
        diag[0] = f(-3).ldexp(exponent);
        let factors = tridiagonal_lu(&band, &diag, &band, 96).unwrap();
        assert_eq!(factors.determinant().unwrap(), f(-3));
    }
}

#[test]
fn malformed_and_empty_inputs() {
    let empty = tridiagonal_lu(&[], &[], &[], 72).unwrap();
    assert_eq!(empty.order(), 0);
    assert_eq!(empty.precision(), 72);
    assert_eq!(empty.solve(&[]).unwrap(), vec![]);
    assert_eq!(empty.determinant().unwrap(), f(1));
    assert_eq!(empty.solve(&[f(1)]), Err(Error::Domain));
    assert_eq!(tridiagonal_lu(&[], &[], &[], 0), Err(Error::Domain));
    assert_eq!(
        tridiagonal_lu(&[], &[], &[], u64::MAX),
        Err(Error::Overflow)
    );
    assert_eq!(
        tridiagonal_lu(&[f(1)], &[f(1)], &[], 32),
        Err(Error::Domain)
    );
    assert_eq!(
        tridiagonal_lu(&[], &[Float::nan(32)], &[], 32),
        Err(Error::Domain)
    );
    assert_eq!(
        tridiagonal_lu(&[], &[f(1).ldexp(1i64 << 59)], &[], 32),
        Err(Error::Overflow)
    );
    let single = tridiagonal_lu(&[], &[f(3)], &[], 96).unwrap();
    assert_eq!(single.solve_transpose(&[f(-6)]).unwrap(), [f(-2)]);
    assert_eq!(single.solve(&[Float::infinity(53)]), Err(Error::Domain));
}

#[cfg(feature = "linalg")]
#[test]
fn shared_factorization_for_many_columns() {
    use puremp::Matrix;
    let a = tridiagonal_lu(&[f(4), f(5)], &[f(0), f(-2), f(1)], &[f(-1), f(2)], 108).unwrap();
    let b = Matrix::new(3, 100, (0..300).map(f).collect());
    let result = a.solve_matrix(&b).unwrap();
    let transposed = a.solve_transpose_matrix(&b).unwrap();
    for j in 0..b.cols() {
        let col = [0, 1, 2].map(|i| b.get(i, j).clone());
        let r = a.solve(&col).unwrap();
        let t = a.solve_transpose(&col).unwrap();
        for (i, v) in r.iter().enumerate() {
            assert_eq!(result.get(i, j), v);
            assert_eq!(transposed.get(i, j), &t[i]);
        }
    }
    #[cfg(feature = "parallel")]
    assert_eq!(a.solve_matrix_parallel(&b).unwrap(), result);
    #[cfg(feature = "parallel")]
    assert_eq!(a.solve_transpose_matrix_parallel(&b).unwrap(), transposed);
    let empty = tridiagonal_lu(&[], &[], &[], 100).unwrap();
    let wide = Matrix::new(0, usize::MAX, vec![]);
    assert_eq!(empty.solve_transpose_matrix(&wide).unwrap(), wide);
    assert_eq!(empty.solve_matrix(&wide).unwrap(), wide);
    assert_eq!(
        a.solve_matrix(&Matrix::new(3, 0, vec![])).unwrap().cols(),
        0
    );
    assert_eq!(
        a.solve_matrix(&Matrix::new(4, 0, vec![])),
        Err(Error::Domain)
    );
}
