//! Tests for generic matrices and exact linear algebra.
#![cfg(all(feature = "matrix", feature = "rational"))]

use puremp::{Int, Matrix, Rational};

fn mi(rows: usize, cols: usize, d: &[i64]) -> Matrix<Int> {
    Matrix::new(rows, cols, d.iter().map(|&x| Int::from(x)).collect())
}
fn mr(rows: usize, cols: usize, d: &[i64]) -> Matrix<Rational> {
    Matrix::new(rows, cols, d.iter().map(|&x| Rational::from(x)).collect())
}

#[test]
fn ring_operations() {
    let a = mi(2, 2, &[1, 2, 3, 4]);
    let b = mi(2, 2, &[5, 6, 7, 8]);
    // product [[19,22],[43,50]]
    assert_eq!(&a * &b, mi(2, 2, &[19, 22, 43, 50]));
    assert_eq!(&a + &b, mi(2, 2, &[6, 8, 10, 12]));
    assert_eq!(a.transpose(), mi(2, 2, &[1, 3, 2, 4]));
    // identity is a mul unit
    assert_eq!(&a * &Matrix::<Int>::identity(2), a);
}

#[test]
fn checked_dimensions_and_coordinates() {
    let mut a = Matrix::try_new(2, 2, vec![1, 2, 3, 4]).unwrap();
    assert!(Matrix::<i32>::try_new(2, 2, vec![]).is_none());
    assert!(Matrix::<()>::try_new(usize::MAX / 2 + 1, 2, vec![]).is_none());
    assert_eq!(a.try_get(1, 0), Some(&3));
    *a.try_get_mut(1, 0).unwrap() = 9;
    assert_eq!(a.get(1, 0), &9);
    assert!(a.try_get(0, 2).is_none());
    assert!(a.try_get_mut(2, 0).is_none());
    assert!(a.try_get(usize::MAX, 0).is_none());
    assert!(std::panic::catch_unwind(|| a.get(0, 2)).is_err());
    assert!(std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| a.set(0, 2, 0))).is_err());
    assert_eq!(a.get(1, 0), &9);

    let empty = Matrix::<i32>::new(usize::MAX, 0, vec![]);
    assert!(empty.try_get(0, 0).is_none());
    assert_eq!(empty.transpose().cols(), usize::MAX);
}

#[test]
fn integer_determinant_bareiss() {
    assert_eq!(mi(2, 2, &[1, 2, 3, 4]).determinant().to_string(), "-2");
    assert_eq!(
        mi(3, 3, &[6, 1, 1, 4, -2, 5, 2, 8, 7])
            .determinant()
            .to_string(),
        "-306"
    );
    // singular
    assert_eq!(
        mi(3, 3, &[1, 2, 3, 4, 5, 6, 7, 8, 9])
            .determinant()
            .to_string(),
        "0"
    );
    // identity
    assert_eq!(Matrix::<Int>::identity(5).determinant().to_string(), "1");
}

#[test]
fn rational_inverse_solve_rank() {
    let a = mr(2, 2, &[4, 7, 2, 6]);
    let inv = a.inverse().unwrap();
    // A * A^-1 == I
    assert_eq!(&a * &inv, Matrix::<Rational>::identity(2));
    assert_eq!(a.determinant().to_string(), "10");

    // Solve [[2,1],[1,3]] x = [1,2] -> x = [1/5, 3/5]
    let m = mr(2, 2, &[2, 1, 1, 3]);
    let x = m.solve(&[Rational::from(1), Rational::from(2)]).unwrap();
    assert_eq!(x[0].to_string(), "1/5");
    assert_eq!(x[1].to_string(), "3/5");

    // singular matrix: no inverse, rank 1
    let s = mr(2, 2, &[1, 2, 2, 4]);
    assert!(s.inverse().is_none());
    assert_eq!(s.rank(), 1);
    assert_eq!(mr(3, 3, &[1, 0, 0, 0, 1, 0, 0, 0, 1]).rank(), 3);
}

#[test]
fn fraction_free_inverse_solve_with_pivots() {
    // A zero leading pivot needs a row exchange during Bareiss elimination.
    let m = mr(3, 3, &[0, 1, 2, 1, 0, 3, 4, 5, 0]);
    let inv = m.inverse().expect("nonsingular");
    assert_eq!(&m * &inv, Matrix::<Rational>::identity(3));
    let x = m
        .solve(&[Rational::from(1), Rational::from(2), Rational::from(3)])
        .unwrap();
    // A·x == b
    for i in 0..3 {
        let mut acc = Rational::ZERO;
        for (j, xj) in x.iter().enumerate() {
            acc = acc.add(&m.get(i, j).mul(xj));
        }
        assert_eq!(acc, Rational::from((i + 1) as i64));
    }
    // Fractional entries + a zero pivot.
    let mf = mr(2, 2, &[0, 3, 2, 5]).scalar_mul(&Rational::new(1.into(), 3.into()));
    assert_eq!(
        &mf * &mf.inverse().unwrap(),
        Matrix::<Rational>::identity(2)
    );
    // Singular matrix still detected.
    assert!(mr(2, 2, &[1, 2, 2, 4]).inverse().is_none());
    assert!(mr(2, 2, &[0, 0, 1, 2]).inverse().is_none());
}

#[cfg(feature = "float")]
#[test]
fn floating_zero_and_identity_workspaces() {
    use puremp::Float;
    for p in [0, 1, 96, 4096] {
        let zero = Matrix::zeros_with_precision(3, 7, p);
        assert_eq!(zero, Matrix::zeros_like(&Float::neg_infinity(p), 3, 7));
        assert!(
            zero.as_slice()
                .iter()
                .all(|x| x.is_zero() && !x.is_sign_negative() && x.precision() == p.max(1))
        );
        let eye = Matrix::identity_like(&Float::neg_zero(p), 3);
        for (i, x) in eye.as_slice().iter().enumerate() {
            assert_eq!(x.precision(), p.max(1));
            assert!(!x.is_sign_negative());
            assert_eq!(x.to_f64(), if i % 4 == 0 { 1.0 } else { 0.0 });
        }
    }
    assert!(
        Matrix::zeros_with_precision(usize::MAX, 0, 3)
            .as_slice()
            .is_empty()
    );
    assert!(std::panic::catch_unwind(|| Matrix::zeros_with_precision(usize::MAX, 2, 53)).is_err());
}

#[test]
fn coordinate_rows_allow_gaps_repetitions_and_signed_cycles() {
    use puremp::{Rational as Q, RingMatrix};
    for n in 4..=22 {
        for k in 0..n {
            let a = Matrix::from_fn(n, n, |i, j| {
                if i == (j + k) % n {
                    Q::new(Int::from(j + 3), Int::from(i + 7))
                } else {
                    Q::ZERO
                }
            });
            let inv = a.inverse().unwrap();
            assert_eq!(a.mul(&inv), Matrix::<Q>::identity(n));
            assert_eq!(a.rank(), n);
            assert_eq!(a.determinant(), a.det());
            assert_eq!(a.right_kernel_basis(), Matrix::zeros(n, 0));
        }
    }
    let b = Matrix::from_fn(8, 8, |i, j| {
        if i != 5 && j == 2 * (i % 3) {
            Q::from(i as i64 + 1)
        } else {
            Q::ZERO
        }
    });
    assert_eq!(b.rank(), 3);
    assert!(b.inverse().is_none());
    assert_eq!(b.determinant(), Q::ZERO);
    for n in [6, 8, 11] {
        let rectangular = Matrix::from_fn(
            8,
            n,
            |i, j| if j < 8 { b.get(i, j).clone() } else { Q::ZERO },
        );
        let kernel = rectangular.right_kernel_basis();
        assert_eq!(kernel.cols(), n - 3);
        assert_eq!(kernel.rank(), n - 3);
        assert_eq!(rectangular.mul(&kernel), Matrix::zeros(8, n - 3));
        assert_eq!(
            kernel,
            Matrix::from_fn(n, n - 3, |i, j| if i == [1, 3, 5, 6, 7, 8, 9, 10][j] {
                Q::ONE
            } else {
                Q::ZERO
            })
        );
    }
}
