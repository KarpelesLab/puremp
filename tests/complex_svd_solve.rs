//! Complex least squares, spectral thresholds and Moore–Penrose identities.
#![cfg(all(feature = "complex", feature = "linalg"))]
use puremp::{Complex, Error, Float, Int, Matrix, RoundingMode::Nearest, linalg::*};
type C = Complex<Float>;
type M = Matrix<C>;
fn f(x: f64) -> Float {
    Float::from_f64(x, 144, Nearest)
}
fn z(a: f64, b: f64) -> C {
    C::new(f(a), f(b))
}
fn power(e: i64) -> Float {
    Float::from_int_exp(&Int::ONE, e, 144, Nearest)
}
fn sample(m: usize, n: usize) -> M {
    M::from_fn(m, n, |i, j| {
        let k = (i * 1237 + j * 29 + i * j * 13 + 51) as i64;
        z((k % 23 - 11) as f64, (k % 37 - 18) as f64)
    })
}
fn product(a: &M, b: &M) -> M {
    a.checked_complex_mul(b, 128, Nearest).unwrap()
}
fn close(a: &M, b: &M) {
    assert_eq!((a.rows(), a.cols()), (b.rows(), b.cols()));
    let eps = power(-86);
    for (x, y) in a.as_slice().iter().zip(b.as_slice()) {
        assert!(x.sub(y).abs() < eps, "{x:?} {y:?}");
    }
}

#[test]
fn solutions_use_both_adjoint_factors() {
    let a = M::new(1, 2, vec![z(1., 0.), z(0., 1.)]);
    let b = [z(6., 6.)];
    let expected = [z(3., 3.), z(3., -3.)];
    let ridge = [z(1., 1.), z(1., -1.)];
    let svd = complex_svd(&a, 160, 16).unwrap();
    assert_eq!(svd.solve(&b, 96).unwrap(), expected);
    assert_eq!(svd.solve_ridge(&b, 96, &f(0.)).unwrap(), expected);
    assert_eq!(svd.solve_ridge(&b, 96, &f(2.)).unwrap(), ridge);
    assert_eq!(complex_least_squares(&a, &b, 96, 16).unwrap(), expected);
    assert_eq!(
        complex_ridge_least_squares(&a, &b, 96, 16, &f(2.)).unwrap(),
        ridge
    );
    let tall = a.adjoint();
    assert_eq!(
        complex_least_squares(&tall, &[z(1., 0.), z(0., -3.)], 96, 0).unwrap(),
        [z(2., 0.)]
    );
}

#[test]
fn all_four_penrose_conditions() {
    let dense = sample(5, 3);
    let mut deficient = dense.clone();
    for i in 0..5 {
        deficient.set(i, 2, deficient.get(i, 1).mul(&z(0., -1.)));
    }
    for a in [
        dense.clone(),
        dense.adjoint(),
        deficient.clone(),
        deficient.adjoint(),
        M::filled(z(0., 0.), 3, 2),
    ] {
        let factors = complex_svd(&a, 168, 48).unwrap();
        let inv = factors.pseudoinverse(108).unwrap();
        assert_eq!((inv.rows(), inv.cols()), (a.cols(), a.rows()));
        assert!(
            inv.as_slice()
                .iter()
                .all(|z| z.re.precision() == 108 && z.im.precision() == 108)
        );
        close(&inv, &complex_pseudoinverse(&a, 108, 48).unwrap());
        let ap = product(&a, &inv);
        let pa = product(&inv, &a);
        close(&product(&ap, &a), &a);
        close(&product(&pa, &inv), &inv);
        close(&ap, &ap.adjoint());
        close(&pa, &pa.adjoint());
        let rhs = sample(a.rows(), 4);
        let fit = factors.solve_matrix(&rhs, 108).unwrap();
        close(&fit, &product(&inv, &rhs));
        close(
            &a.checked_adjoint_mul(&product(&a, &fit).sub(&rhs), 108, Nearest)
                .unwrap(),
            &M::filled(z(0., 0.), a.cols(), rhs.cols()),
        );
    }
}

#[test]
fn strict_relative_cutoff_and_condition_number() {
    let zero = z(0., 0.);
    let tiny = power(-90);
    let a = M::new(
        2,
        2,
        vec![
            z(0., 1.),
            zero.clone(),
            zero.clone(),
            C::new(tiny.clone(), f(0.)),
        ],
    );
    let b = [z(1., 0.), C::new(f(0.), tiny.clone())];
    let factors = complex_svd(&a, 144, 0).unwrap();
    assert_eq!(factors.rank(90).unwrap(), 1);
    assert_eq!(factors.rank(91).unwrap(), 2);
    assert_eq!(factors.rank_with_rcond(&tiny).unwrap(), 1);
    assert_eq!(factors.rank_with_rcond(&f(0.)).unwrap(), 2);
    assert_eq!(factors.rank_with_rcond(&f(1.)).unwrap(), 0);
    assert!(factors.condition_number(90).unwrap().is_infinite());
    assert!(complex_condition_number(&a, 90, 0).unwrap().is_infinite());
    assert_eq!(
        complex_condition_number_with_rcond(&a, 90, 0, &f(0.)).unwrap(),
        power(90)
    );
    assert_eq!(
        factors.condition_number_with_rcond(90, &f(0.)).unwrap(),
        power(90)
    );
    let cut = [z(0., -1.), zero.clone()];
    let full = [z(0., -1.), z(0., 1.)];
    assert_eq!(factors.solve_with_rcond(&b, 128, &tiny).unwrap(), cut);
    assert_eq!(factors.solve_with_rcond(&b, 64, &f(0.)).unwrap(), full);
    assert_eq!(
        complex_least_squares_with_rcond(&a, &b, 64, 0, &f(0.)).unwrap(),
        full
    );
    let inv = complex_pseudoinverse_with_rcond(&a, 120, 0, &tiny).unwrap();
    assert_eq!(inv, factors.pseudoinverse_with_rcond(120, &tiny).unwrap());
    assert_eq!(inv.get(1, 1), &zero);
    assert_eq!(factors.solve_ridge(&b, 64, &tiny).unwrap()[1], z(0., 0.5));
}

#[test]
fn batched_fits_match_mixed_precision_columns() {
    let a = sample(8, 5);
    let mut b = sample(8, 3);
    b.set(
        5,
        2,
        C::new(Float::from_f64(1.25, 640, Nearest), power(-1000)),
    );
    let factors = complex_svd(&a, 148, 48).unwrap();
    let plain = factors.solve_matrix(&b, 100).unwrap();
    let ridge = factors.solve_matrix_ridge(&b, 100, &f(3.)).unwrap();
    let truncated = factors.solve_matrix_with_rcond(&b, 100, &f(0.125)).unwrap();
    close(
        &plain,
        &complex_least_squares_matrix(&a, &b, 100, 48).unwrap(),
    );
    close(
        &ridge,
        &complex_ridge_least_squares_matrix(&a, &b, 100, 48, &f(3.)).unwrap(),
    );
    for j in 0..b.cols() {
        let col = |a: &M| {
            (0..a.rows())
                .map(|i| a.get(i, j).clone())
                .collect::<Vec<_>>()
        };
        let rhs = col(&b);
        assert_eq!(col(&plain), factors.solve(&rhs, 100).unwrap());
        assert_eq!(col(&ridge), factors.solve_ridge(&rhs, 100, &f(3.)).unwrap());
        assert_eq!(
            col(&truncated),
            factors.solve_with_rcond(&rhs, 100, &f(0.125)).unwrap()
        );
    }
}

#[test]
#[cfg(feature = "parallel")]
fn parallel_projections_match_both_serial_stages() {
    let a = sample(31, 17);
    let b = sample(31, 24);
    let factors = complex_svd(&a, 112, 64).unwrap();
    let plain = factors.solve_matrix(&b, 96).unwrap();
    let ridge = factors.solve_matrix_ridge(&b, 96, &f(2.)).unwrap();
    let cut = factors.solve_matrix_with_rcond(&b, 96, &f(0.1)).unwrap();
    for workers in [1, 2, 5] {
        puremp::parallel::with_threads(workers, || {
            assert_eq!(factors.solve_matrix_parallel(&b, 96).unwrap(), plain);
            assert_eq!(
                factors.solve_matrix_ridge_parallel(&b, 96, &f(2.)).unwrap(),
                ridge
            );
            assert_eq!(
                factors
                    .solve_matrix_with_rcond_parallel(&b, 96, &f(0.1))
                    .unwrap(),
                cut
            );
        });
    }
}

#[test]
fn malformed_factors_and_bad_parameters() {
    let a = sample(3, 2);
    let b = sample(3, 1);
    let rhs = b.as_slice();
    let d = complex_svd(&a, 96, 32).unwrap();
    assert_eq!(d.solve(&[], 64), Err(Error::Domain));
    assert_eq!(d.solve(rhs, 0), Err(Error::Domain));
    assert_eq!(d.solve_ridge(rhs, 64, &f(-1.)), Err(Error::Domain));
    assert_eq!(d.solve_matrix(&sample(2, 1), 80), Err(Error::Domain));
    assert_eq!(d.rank_with_rcond(&f(1.1)), Err(Error::Domain));
    assert_eq!(d.rank(1 << 30), Err(Error::ResourceLimit));
    assert_eq!(
        complex_least_squares(&a, rhs, 80, 0),
        Err(Error::NoConvergence)
    );
    assert_eq!(
        complex_ridge_least_squares(&a, rhs, 80, 0, &Float::nan(53)),
        Err(Error::Domain)
    );
    assert_eq!(
        complex_least_squares_matrix(&a, &sample(1, 3), 80, 0),
        Err(Error::Domain)
    );
    let mut badvec = rhs.to_vec();
    badvec[0].im = Float::infinity(64);
    assert_eq!(
        complex_least_squares(&a, &badvec, 80, 0),
        Err(Error::Domain)
    );
    let mut bad = d.clone();
    bad.singular_values.reverse();
    assert_eq!(bad.pseudoinverse(80), Err(Error::Domain));
    bad.singular_values.pop();
    assert_eq!(bad.solve(rhs, 80), Err(Error::Domain));
    let mut bad = d;
    bad.vh.as_mut_slice()[0].re = Float::nan(80);
    assert_eq!(bad.solve(rhs, 80), Err(Error::Domain));
}
#[test]
fn zero_dimensions_and_allocation_errors() {
    let a = M::new(0, 5, vec![]);
    assert_eq!(
        complex_least_squares(&a, &[], 72, 0).unwrap(),
        vec![z(0., 0.); 5]
    );
    assert_eq!(complex_condition_number(&a, 72, 0), Err(Error::Domain));
    assert_eq!(complex_pseudoinverse(&a, 72, 0).unwrap(), a.adjoint());
    assert_eq!(
        complex_least_squares_matrix(&a, &M::new(0, 3, vec![]), 72, 0).unwrap(),
        M::filled(z(0., 0.), 5, 3)
    );
    let tall = a.adjoint();
    assert!(
        complex_least_squares(&tall, &vec![z(1., 0.); 5], 72, 0)
            .unwrap()
            .is_empty()
    );
    let wide = M::new(0, usize::MAX, vec![]);
    let d = complex_svd(&wide, 80, 0).unwrap();
    assert_eq!(d.solve(&[], 80), Err(Error::ResourceLimit));
    assert_eq!(
        d.solve_matrix(&M::new(0, 2, vec![]), 80),
        Err(Error::Overflow)
    );
    assert_eq!(d.pseudoinverse(80).unwrap(), wide.adjoint());
}
