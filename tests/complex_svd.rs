//! Singular triplets, rank deficiency and independent tiny columns.
#![cfg(all(feature = "linalg", feature = "complex"))]
use puremp::{
    Complex, Error, Float, Int, Matrix,
    RoundingMode::Nearest,
    linalg::{complex_singular_values, complex_svd},
};
type M = Matrix<Complex<Float>>;
fn f(x: f64) -> Float {
    Float::from_f64(x, 128, Nearest)
}
fn z(a: f64, b: f64) -> Complex<Float> {
    Complex::new(f(a), f(b))
}
fn adj(a: &M) -> M {
    Matrix::new(
        a.cols(),
        a.rows(),
        a.transpose().as_slice().iter().map(Complex::conj).collect(),
    )
}
fn check(a: &M) {
    let d = complex_svd(a, 128, 32).unwrap();
    assert_eq!(
        complex_singular_values(a, 128, 32).unwrap(),
        d.singular_values
    );
    let k = a.rows().min(a.cols());
    let id = Matrix::identity_like(&z(1., 0.), k);
    let mut s = id.clone();
    for (i, sigma) in d.singular_values.iter().enumerate() {
        s.set(i, i, Complex::new(sigma.clone(), f(0.)));
    }
    assert!(d.singular_values.windows(2).all(|p| p[0] >= p[1]));
    let close = |a: &M, b: &M| {
        let r = a.sub(b);
        assert!(r.as_slice().iter().all(|v| v.abs() < f(1e-34)), "{r:?}");
    };
    close(&d.u.mul(&s).mul(&d.vh), a);
    close(&adj(&d.u).mul(&d.u), &id);
    close(&d.vh.mul(&adj(&d.vh)), &id);
}

#[test]
fn projections_and_reconstruction() {
    let a = M::new(
        4,
        3,
        (0..12)
            .map(|i| z((i * i % 7) as f64, (i * 3 % 11) as f64))
            .collect(),
    );
    check(&a);
    check(&adj(&a));
    check(&M::filled(z(3., -4.), 3, 2));
    check(&M::filled(z(0., 0.), 4, 3));
    assert_eq!(complex_svd(&a, 96, 0), Err(Error::NoConvergence));
    assert_eq!(complex_svd(&a, 0, 9), Err(Error::Domain));
}

#[test]
fn local_relative_threshold() {
    let tiny = Float::from_int_exp(&Int::ONE, -500, 128, Nearest);
    let mut a = M::identity_like(&z(1., 0.), 2);
    a.set(1, 1, Complex::new(f(0.), tiny.clone()));
    let d = complex_svd(&a, 128, 0).unwrap();
    assert_eq!(d.singular_values, [f(1.), tiny]);
    let d = complex_svd(&M::new(0, usize::MAX, vec![]), 128, 0).unwrap();
    assert_eq!(d.vh.cols(), usize::MAX);
}

#[test]
fn complex_phase_with_known_singular_values() {
    // A = diag(10, 5) V* with V = [3, 4i; 4i, 3] / 5. Neither
    // column alone determines a singular value before a rotation.
    let a = M::new(2, 2, vec![z(6., 0.), z(0., -8.), z(0., -4.), z(3., 0.)]);
    let d = complex_svd(&a, 128, 1).unwrap();
    assert_eq!(d.singular_values, [f(10.), f(5.)]);
    check(&a);
}

#[test]
fn values_only_convergence_and_domain() {
    let mut a = M::filled(z(2., -1.), 5, 4);
    assert_eq!(
        complex_singular_values(&a, 80, 0),
        Err(Error::NoConvergence)
    );
    assert_eq!(complex_singular_values(&a, 0, 8), Err(Error::Domain));
    assert_eq!(
        complex_singular_values(&a, 1 << 30, 8),
        Err(Error::ResourceLimit)
    );
    a.as_mut_slice()[0].re = Float::nan(80);
    assert_eq!(complex_singular_values(&a, 80, 8), Err(Error::Domain));
    for (rows, cols) in [(0, usize::MAX), (usize::MAX, 0)] {
        assert!(
            complex_singular_values(&M::new(rows, cols, vec![]), 80, 0)
                .unwrap()
                .is_empty()
        );
    }
}

#[test]
fn disjoint_supports_have_exact_singular_values_with_no_sweeps() {
    let mut a = M::filled(z(0., 0.), 7, 4);
    a.set(0, 2, z(0., 3.));
    a.set(1, 2, z(-4., 0.));
    a.set(4, 0, z(-8., 6.));
    a.set(2, 3, z(0., -2.));
    for b in [&a, &a.adjoint()] {
        let values = complex_singular_values(b, 53, 0).unwrap();
        assert_eq!(values, [f(10.), f(5.), f(2.), f(0.)]);
        assert!(values.iter().all(|s| s.precision() == 53));
        assert_eq!(values, complex_svd(b, 53, 0).unwrap().singular_values);
        check(b);
    }
}

#[test]
fn zero_sweep_budget_checks_the_relative_boundary() {
    // For two rows the working precision is p + 34. A second column
    // [r, 1] has relative inner product |r| / hypot(r, 1) with [1, 0].
    for p in [32, 53, 127, 192] {
        let power = |e| Float::from_int_exp(&Int::ONE, e, p, Nearest);
        for (x, y) in [(0, 0), (-501, 500), (421, -122), (1001, 1003)] {
            for offset in [-20, -3, -1, 0, 1, 3, 20] {
                for both in [false, true] {
                    let r = power(y - p as i64 - 10 + offset);
                    let zero = Float::zero(p);
                    let a = M::new(
                        2,
                        2,
                        vec![
                            Complex::new(power(x), zero.clone()),
                            Complex::new(r.clone(), if both { r } else { zero.clone() }),
                            Complex::new(zero.clone(), zero.clone()),
                            Complex::new(zero, power(y)),
                        ],
                    );
                    let result = complex_singular_values(&a, p, 0);
                    if offset > 0 || (offset == 0 && both) {
                        assert_eq!(result, Err(Error::NoConvergence));
                    } else {
                        assert_eq!(result.unwrap(), [power(x.max(y)), power(x.min(y))]);
                    }
                }
            }
        }
    }
}

#[test]
fn repeated_cancellation_and_an_independent_tiny_row() {
    let a = M::from_rows(vec![
        vec![z(1., 0.), z(0., 0.), z(-1., 5.)],
        vec![z(0., 0.), z(1., 0.), z(-3., -1.)],
        vec![z(0., 0.), z(0., -1.), z(-1., 3.)],
    ]);
    // The third column combines the first two. No individual rotation
    // cancels every component to the working accuracy.
    let d = complex_svd(&a, 160, 16).unwrap();
    assert!(d.singular_values[2].is_zero());
    assert_eq!(d.rank(160).unwrap(), 2);
    assert_eq!(
        complex_singular_values(&a, 160, 16).unwrap(),
        d.singular_values
    );
    let mut b = M::from_fn(4, 3, |i, j| {
        if i < 3 {
            a.get(i, j).clone()
        } else {
            z(0., 0.)
        }
    });
    b.set(
        3,
        2,
        Complex::new(Float::from_int_exp(&Int::ONE, -3000, 160, Nearest), f(0.)),
    );
    let s = complex_singular_values(&b, 160, 64).unwrap();
    // The last coordinate of the unit null vector has magnitude
    // 1 / sqrt(1 + |-1+5i|² + |-3-i|²).
    let expected = f(1.).checked_sqrt_ratio(&f(37.), 160, Nearest).unwrap();
    assert_eq!(s[2].checked_ldexp(3000).unwrap(), expected);
}
