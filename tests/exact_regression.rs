//! Penrose equations, projections and weighted fits over Q.
#![cfg(all(feature = "matrix", feature = "rational"))]

use puremp::{Int, Matrix, Rational as Q};
type M = Matrix<Q>;

fn matrix(rows: usize, cols: usize, a: &[i64]) -> M {
    M::new(rows, cols, a.iter().copied().map(Q::from).collect())
}

fn penrose(a: &M) {
    let p = a.pseudoinverse();
    assert_eq!((p.rows(), p.cols()), (a.cols(), a.rows()));
    let left = a.mul(&p);
    let right = p.mul(a);
    assert_eq!(left.mul(a), *a);
    assert_eq!(right.mul(&p), p);
    assert_eq!(left.transpose(), left);
    assert_eq!(right.transpose(), right);
    assert_eq!(a.column_projector(), left);
    assert_eq!(a.row_projector(), right);
    let leverage = a.leverage_scores();
    for (i, x) in leverage.iter().enumerate() {
        assert_eq!(x, left.get(i, i));
        assert!(x >= &Q::ZERO && x <= &Q::ONE);
    }
    assert_eq!(
        leverage.iter().sum::<Q>(),
        Q::from_integer(Int::from(a.rank()))
    );
    let b = M::from_fn(a.rows(), 3, |i, j| Q::from((i * j + 1) as i64));
    let x = a.least_squares(&b).unwrap();
    assert_eq!(p.mul(&b), x);
    assert_eq!(a.ridge_least_squares(&b, &Q::ZERO), Some(x.clone()));
    assert_eq!(a.transpose().mul(&a.mul(&x).sub(&b)), M::zeros(a.cols(), 3));
    assert_eq!(right.mul(&x), x);
}

#[test]
fn all_ranks_and_transposes() {
    for m in 0..=7 {
        for n in 0..=7 {
            for r in 0..=m.min(n) {
                let factor = |rows, cols| {
                    M::from_fn(rows, cols, |i, j| {
                        if i == j {
                            Q::ONE
                        } else if i > j {
                            Q::new(Int::from(i + 3 * j), Int::from(1 + i * j))
                        } else {
                            Q::ZERO
                        }
                    })
                };
                let a = factor(m, r).mul(&factor(n, r).transpose());
                assert_eq!(a.rank(), r);
                penrose(&a);
            }
        }
    }
    let mut a = M::from_fn(8, 7, |i, j| if i == j { Q::ONE } else { Q::ZERO });
    a.set(0, 0, Q::from(65521));
    penrose(&a);
    penrose(&a.transpose());
}

#[test]
fn singular_design_can_have_residual_and_nonunique_coefficients() {
    let a = matrix(3, 3, &[0, 0, 0, 1, 2, 1, 2, 4, 2]);
    let b = matrix(3, 1, &[9, 2, 4]);
    let x = a.least_squares(&b).unwrap();
    let third: Q = "1/3".parse().unwrap();
    assert_eq!(x, matrix(3, 1, &[1, 2, 1]).scalar_mul(&third));
    assert_eq!(
        a.leverage_scores(),
        [Q::ZERO, "1/5".parse().unwrap(), "4/5".parse().unwrap()]
    );
    assert!(a.solve_affine(&b).is_none());
    penrose(&a);
}

#[test]
fn weights_and_ridge_agree_with_augmented_system() {
    for a in [
        matrix(4, 2, &[1, 2, 1, 3, 1, 4, 1, 5]),
        matrix(2, 4, &[1, 3, 5, 7, 1, 0, 1, 0]),
        matrix(2, 3, &[0, 1, 3, 0, 2, 6]),
        M::zeros(2, 4),
    ] {
        let (m, n) = (a.rows(), a.cols());
        let b = M::from_fn(m, 2, |i, j| Q::from((i + j) as i64));
        for drop in [false, true] {
            let s: Vec<_> = (0..m)
                .map(|i| Q::from((i + usize::from(!drop)) as i64))
                .collect();
            let w: Vec<_> = s.iter().map(Q::square).collect();
            for l in [Q::ZERO, "2/3".parse().unwrap()] {
                let design = M::from_fn(m + n, n, |i, j| {
                    if i < m {
                        a.get(i, j).mul(&s[i])
                    } else if i == m + j {
                        l.clone()
                    } else {
                        Q::ZERO
                    }
                });
                let rhs = M::from_fn(m + n, 2, |i, j| {
                    if i < m {
                        b.get(i, j).mul(&s[i])
                    } else {
                        Q::ZERO
                    }
                });
                let x = a.weighted_ridge_least_squares(&b, &w, &l).unwrap();
                assert_eq!(design.least_squares(&rhs), Some(x.clone()));
                if l.is_zero() {
                    assert_eq!(a.weighted_least_squares(&b, &w), Some(x));
                }
                let y = a.ridge_least_squares(&b, &l).unwrap();
                let at = a.transpose();
                assert_eq!(at.mul(&b.sub(&a.mul(&y))), y.scalar_mul(&l.square()));
            }
        }
        assert_eq!(
            a.weighted_least_squares(&b, &vec![Q::ZERO; m]),
            Some(M::zeros(n, 2))
        );
        assert!(a.least_squares(&M::zeros(m + 1, 1)).is_none());
        assert!(a.ridge_least_squares(&b, &Q::MINUS_ONE).is_none());
        assert!(a.weighted_least_squares(&b, &[]).is_none());
        assert!(
            a.weighted_least_squares(&b, &vec![Q::MINUS_ONE; m])
                .is_none()
        );
        assert_eq!(a.least_squares(&M::zeros(m, 0)), Some(M::zeros(n, 0)));
    }
}
