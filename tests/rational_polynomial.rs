//! Exact polynomial calculus and shortest matrix recurrences.
#![cfg(all(feature = "rational", feature = "poly", feature = "matrix"))]
use puremp::{Matrix, Poly, Rational as Q, RingMatrix};

type M = Matrix<Q>;
fn poly(c: &[i64]) -> Poly<Q> {
    Poly::new(c.iter().copied().map(Q::from).collect())
}

#[test]
fn mixed_repeated_factors_and_projected_recurrences() {
    // Two copies of x²+1, a Jordan block at 3 and a singleton at 3.
    let a = M::from_fn(7, 7, |i, j| {
        Q::from(match (i, j) {
            (0, 1) | (2, 3) | (4, 5) => 1,
            (1, 0) | (3, 2) => -1,
            (k, l) if k == l && k >= 4 => 3,
            _ => 0,
        })
    });
    let irred = poly(&[1, 0, 1]);
    let linear = poly(&[-3, 1]);
    let f = irred.mul(&linear).mul(&linear);
    assert_eq!(a.minimal_polynomial(), Some(f.clone()));
    assert!(a.characteristic_polynomial().rem(&f).is_zero());
    assert_eq!(a.evaluate_polynomial(&f), Some(M::zeros(7, 7)));
    let b = M::from_fn(7, 2, |i, j| if i == j * 4 { Q::ONE } else { Q::ZERO });
    let g = irred.mul(&linear);
    assert_eq!(a.minimal_polynomial_on(&b), Some(g.clone()));
    assert_eq!(a.apply_polynomial(&g, &b), Some(M::zeros(7, 2)));
    assert_ne!(a.evaluate_polynomial(&g), Some(M::zeros(7, 7)));
    assert_eq!(a.minimal_polynomial_on(&M::zeros(7, 3)), Some(poly(&[1])));
    assert_eq!(a.minimal_polynomial_on(&M::zeros(7, 0)), Some(poly(&[1])));
}

#[test]
fn degree_bounds_and_bad_modular_images() {
    for n in [1, 4, 8, 13, 26] {
        for d in [1, 65521] {
            let b = Q::new(1.into(), d.into());
            let a = M::from_fn(n, n, |i, j| if j == i + 1 { b.clone() } else { Q::ZERO });
            assert_eq!(a.minimal_polynomial(), Some(Poly::monomial(Q::ONE, n)));
            let v = M::from_fn(n, 1, |i, _| Q::from(i64::from(i == n / 2)));
            assert_eq!(
                a.minimal_polynomial_on(&v),
                Some(Poly::monomial(Q::ONE, n / 2 + 1))
            );
        }
    }
    let d = M::from_fn(20, 20, |i, j| {
        if i == j {
            Q::from((i % 3) as i64)
        } else {
            Q::ZERO
        }
    });
    assert_eq!(d.minimal_polynomial(), Some(poly(&[0, 2, -3, 1])));
    let v = M::from_fn(20, 2, |i, j| Q::from(i64::from(i % 3 == j + 1)));
    assert_eq!(d.minimal_polynomial_on(&v), Some(poly(&[2, -3, 1])));
}

#[test]
fn dense_cyclic_and_rank_deficient_inputs() {
    for n in [3, 8, 16] {
        // Distinct diagonal entries, upper triangular with a full superdiagonal.
        let a = M::from_fn(n, n, |i, j| {
            if i <= j {
                Q::from((i + j + 1) as i64)
            } else {
                Q::ZERO
            }
        });
        assert_eq!(a.minimal_polynomial(), Some(Poly::new(a.charpoly())));
        let ones = M::filled(Q::ONE, n, n);
        assert_eq!(ones.minimal_polynomial(), Some(poly(&[0, -(n as i64), 1])));
        assert_eq!(
            ones.minimal_polynomial_on(&ones),
            Some(poly(&[-(n as i64), 1]))
        );
    }
}

#[test]
fn blocked_evaluation_matches_direct_horner() {
    let a = M::from_fn(5, 5, |i, j| {
        Q::new((i as i64 - j as i64).into(), (j as i64 + 1).into())
    });
    let b = M::from_fn(5, 3, |i, j| Q::from((i + j) as i64));
    let mut coefficients = Vec::new();
    for i in 0..=50 {
        let p = Poly::new(coefficients.clone());
        let direct = p.coeffs().iter().rev().fold(M::zeros(5, 5), |x, c| {
            a.mul(&x).add(&M::identity(5).scalar_mul(c))
        });
        assert_eq!(a.evaluate_polynomial(&p), Some(direct.clone()));
        assert_eq!(a.apply_polynomial(&p, &b), Some(direct.mul(&b)));
        coefficients.push(Q::from(i - 4));
    }
}

#[test]
fn rational_functions_check_poles() {
    let a = M::from_rows(vec![vec![Q::ONE, Q::from(2)], vec![Q::ZERO, Q::ONE]]);
    let p = poly(&[0, 1]);
    let q = poly(&[1, 0, 1]);
    let v = a.evaluate_rational_function(&p, &q).unwrap();
    assert_eq!(a.evaluate_polynomial(&q).unwrap().mul(&v), a);
    let at_one = poly(&[-1, 1]);
    assert_eq!(a.evaluate_rational_function(&at_one, &at_one), None);
    assert_eq!(a.evaluate_rational_function(&p, &Poly::zero()), None);
    assert_eq!(a.evaluate_polynomial(&Poly::zero()), Some(M::zeros(2, 2)));
}

#[test]
fn nonsquare_and_empty() {
    let a = M::zeros(0, 0);
    let b = M::zeros(0, 3);
    let x = poly(&[0, 1]);
    assert_eq!(a.minimal_polynomial(), Some(poly(&[1])));
    assert_eq!(a.minimal_polynomial_on(&b), Some(poly(&[1])));
    assert_eq!(a.apply_polynomial(&x, &b), Some(b.clone()));
    assert_eq!(a.evaluate_polynomial(&x), Some(a.clone()));
    assert_eq!(b.minimal_polynomial(), None);
    assert_eq!(b.minimal_polynomial_on(&a), None);
    assert_eq!(b.apply_polynomial(&x, &a), None);
    assert_eq!(b.evaluate_polynomial(&x), None);
    assert_eq!(a.apply_polynomial(&x, &M::identity(2)), None);
    assert_eq!(a.minimal_polynomial_on(&M::identity(2)), None);
}
