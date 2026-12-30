//! High-precision reconstruction, orthogonality and convergence checks.
#![cfg(feature = "linalg")]

use puremp::{
    Error, Float, Int, Matrix,
    RoundingMode::Nearest,
    linalg::{qr, svd, symmetric_eigen},
};

type M = Matrix<Float>;
const P: u64 = 140;
fn num(i: i64) -> Float {
    Float::from_int(&Int::from(i), P, Nearest)
}
fn pow2(e: i64) -> Float {
    Float::from_int_exp(&Int::ONE, e, P, Nearest)
}
fn matrix(m: usize, n: usize, entries: &[i64]) -> M {
    Matrix::new(m, n, entries.iter().copied().map(num).collect())
}
fn diagonal(values: &[Float]) -> M {
    let mut d = Matrix::filled(num(0), values.len(), values.len());
    for (k, s) in values.iter().enumerate() {
        assert_eq!(s.precision(), P);
        d.set(k, k, s.clone());
    }
    d
}
fn shape(a: &M) -> (usize, usize) {
    (a.rows(), a.cols())
}
fn close(a: &M, b: &M) {
    assert_eq!(shape(a), shape(b));
    let tol = pow2(-114);
    for (i, (x, y)) in a.as_slice().iter().zip(b.as_slice()).enumerate() {
        assert_eq!(x.precision(), P);
        assert!((x - y).abs() < tol, "entry {i} differs: {x} vs {y}");
    }
}
fn orthogonal(a: &M) {
    assert!(a.as_slice().iter().all(|x| x.precision() == P));
    close(&a.transpose().mul(a), &M::identity_like(&num(1), a.cols()));
}
fn check_qr(a: &M) {
    let factors = qr(a, P).unwrap();
    let (m, n) = shape(a);
    let k = m.min(n);
    assert_eq!(shape(&factors.q), (m, k));
    assert_eq!(shape(&factors.r), (k, n));
    for row in 0..k {
        for col in 0..row {
            assert!(factors.r.get(row, col).is_zero());
        }
    }
    orthogonal(&factors.q);
    close(&factors.q.mul(&factors.r), a);
}
fn check_svd(a: &M) {
    let factors = svd(a, P, 32).unwrap();
    let (m, n) = shape(a);
    let k = m.min(n);
    assert_eq!(shape(&factors.u), (m, k));
    assert_eq!(shape(&factors.vt), (k, n));
    assert_eq!(factors.singular_values.len(), k);
    assert!(
        factors
            .singular_values
            .iter()
            .all(|s| !s.is_sign_negative())
    );
    assert!(factors.singular_values.windows(2).all(|p| p[0] >= p[1]));
    orthogonal(&factors.u);
    orthogonal(&factors.vt.transpose());
    close(
        &factors
            .u
            .mul(&diagonal(&factors.singular_values))
            .mul(&factors.vt),
        a,
    );
}

#[test]
fn rectangular_and_rank_deficient() {
    for a in [
        matrix(1, 1, &[-8]),
        matrix(3, 1, &[3, 0, 4]),
        matrix(3, 3, &[12, -51, 4, 6, 167, -68, -4, 24, -41]),
        matrix(4, 3, &[1, 2, 3, 4, 7, 6, 7, 8, 9, 4, -5, 6]),
        matrix(4, 3, &[1, 2, 1, 3, 4, 3, 1, 0, 1, -1, 5, -1]),
        matrix(3, 3, &[0, 0, 1, 0, 0, 2, 0, 0, 3]),
        matrix(3, 3, &[1, 2, 3, 2, 4, 6, 3, 6, 9]),
        M::filled(num(0), 4, 3),
    ] {
        check_qr(&a);
        check_qr(&a.transpose());
        check_svd(&a);
        check_svd(&a.transpose());
    }
}

#[test]
fn singular_values_and_extreme_scales() {
    let a = matrix(3, 2, &[3, 0, 4, 0, 0, -8]);
    assert_eq!(svd(&a, P, 0).unwrap().singular_values, [num(8), num(5)]);
    let d = diagonal(&[pow2(-5000), pow2(5000), num(-1)]);
    let s = svd(&d, P, 0).unwrap();
    assert_eq!(s.singular_values, [pow2(5000), num(1), pow2(-5000)]);
    orthogonal(&s.u);
    orthogonal(&s.vt.transpose());
    let small = pow2(-210);
    let a = Matrix::new(2, 2, vec![num(1), num(1), small.clone(), -small.clone()]);
    let sv = svd(&a, P, 4).unwrap();
    let sqrt_two = num(2).sqrt(P, Nearest);
    assert_eq!(sv.singular_values, [sqrt_two.clone(), small * sqrt_two]);
}

#[test]
fn symmetric_eigenpairs() {
    let a = matrix(2, 2, &[2, 1, 1, 2]);
    assert_eq!(symmetric_eigen(&a, P, 1).unwrap().values, [num(1), num(3)]);
    for a in [
        a,
        matrix(1, 1, &[-1]),
        matrix(3, 3, &[1, 1, 1, 1, 1, 1, 1, 1, 1]),
        matrix(4, 4, &[3, -1, 2, 4, -1, 6, 3, 0, 2, 3, -8, -4, 4, 0, -4, 5]),
        M::filled(num(0), 4, 4),
        diagonal(&[num(3), num(-2), num(0)]),
    ] {
        let e = symmetric_eigen(&a, P, 32).unwrap();
        assert_eq!(e.values.len(), a.rows());
        assert!(e.values.windows(2).all(|p| p[0] <= p[1]));
        orthogonal(&e.vectors);
        let vd = e.vectors.mul(&diagonal(&e.values));
        close(&a.mul(&e.vectors), &vd);
        close(&vd.mul(&e.vectors.transpose()), &a);
    }
}

#[test]
fn zero_dimensions() {
    for (m, n) in [(0, 0), (5, 0), (0, 7), (usize::MAX, 0), (0, usize::MAX)] {
        let a = M::new(m, n, vec![]);
        let factors = qr(&a, P).unwrap();
        assert_eq!(shape(&factors.q), (m, 0));
        assert_eq!(shape(&factors.r), (0, n));
        let s = svd(&a, P, 0).unwrap();
        assert_eq!(shape(&s.u), (m, 0));
        assert_eq!(shape(&s.vt), (0, n));
        assert!(s.singular_values.is_empty());
    }
    assert!(
        symmetric_eigen(&M::new(0, 0, vec![]), P, 0)
            .unwrap()
            .values
            .is_empty()
    );
}

#[test]
fn convergence_and_invalid_input() {
    let a = matrix(2, 2, &[1, 1, 1, 2]);
    assert_eq!(symmetric_eigen(&a, P, 0), Err(Error::NoConvergence));
    assert_eq!(svd(&a, P, 0), Err(Error::NoConvergence));
    assert_eq!(qr(&a, 0), Err(Error::Domain));
    assert_eq!(svd(&a, u64::MAX, 1), Err(Error::Overflow));
    assert_eq!(
        symmetric_eigen(&matrix(2, 1, &[1, 2]), P, 4),
        Err(Error::Domain)
    );
    let mut b = a;
    // The difference would disappear after rounding to working precision.
    b.set(1, 0, Float::from_int(&Int::ONE, 400, Nearest) + pow2(-300));
    assert_eq!(symmetric_eigen(&b, P, 4), Err(Error::Domain));
    for invalid in [Float::infinity(P), Float::nan(P), Float::neg_infinity(P)] {
        let bad = M::new(1, 1, vec![invalid]);
        assert_eq!(qr(&bad, P), Err(Error::Domain));
        assert_eq!(svd(&bad, P, 16), Err(Error::Domain));
        assert_eq!(symmetric_eigen(&bad, P, 16), Err(Error::Domain));
    }
}

#[test]
fn local_convergence_and_componentwise_deflation() {
    let mut blocks = matrix(3, 3, &[0, 0, 0, 0, 0, 1, 0, 1, 0]);
    blocks.set(0, 0, pow2(5000));
    let eigen = symmetric_eigen(&blocks, P, 1).unwrap();
    assert_eq!(eigen.values, [num(-1), num(1), pow2(5000)]);

    // Exactly collinear integer columns can leave parallel roundoff
    // residuals that never become relatively orthogonal.
    let rank_one = Matrix::new(
        6,
        6,
        (1..=6)
            .flat_map(|i| (1..=6).map(move |j| num(i * j)))
            .collect(),
    );
    for p in [32, 64, 135] {
        let s = svd(&rank_one, p, 8).unwrap();
        assert_eq!(s.singular_values[0], num(91));
        assert!(s.singular_values[1..].iter().all(Float::is_zero));
    }
    check_svd(&rank_one);
}

#[test]
fn checked_exponents_and_working_precision() {
    let input = matrix(1, 1, &[1]);
    assert_eq!(qr(&input, 1 << 30), Err(Error::ResourceLimit));
    assert_eq!(svd(&input, 1 << 30, 1), Err(Error::ResourceLimit));
    assert_eq!(
        symmetric_eigen(&input, 1 << 30, 1),
        Err(Error::ResourceLimit)
    );
    for e in [i64::MIN, i64::MAX] {
        let extreme = Matrix::new(1, 1, vec![Float::from_int_exp(&Int::ONE, e, 1, Nearest)]);
        assert_eq!(qr(&extreme, P), Err(Error::Overflow));
        assert_eq!(svd(&extreme, P, 1), Err(Error::Overflow));
        assert_eq!(symmetric_eigen(&extreme, P, 1), Err(Error::Overflow));
    }
}

#[test]
fn minimum_norm_least_squares() {
    use puremp::linalg::least_squares;
    // The residual [1,-2,1] is perpendicular to both columns.
    let a = matrix(3, 2, &[1, 0, 1, 1, 1, 2]);
    let x = least_squares(&a, &[num(3), num(3), num(9)], P, 24).unwrap();
    assert_eq!(x, [num(2), num(3)]);
    let wide = matrix(2, 3, &[1, 0, 1, 0, 1, 1]);
    let x = least_squares(&wide, &[num(4), num(5)], P, 24).unwrap();
    assert_eq!(x, [num(1), num(2), num(3)]);
    let singular = matrix(3, 2, &[1, 2, 2, 4, 3, 6]);
    let x = least_squares(&singular, &[num(5), num(10), num(15)], P, 24).unwrap();
    assert_eq!(x, [num(1), num(2)]);
    assert_eq!(least_squares(&a, &[num(1)], P, 24), Err(Error::Domain));
    assert_eq!(
        least_squares(&a, &[num(1), num(0), Float::nan(P)], P, 24),
        Err(Error::Domain)
    );
    assert_eq!(
        least_squares(&a, &[num(1), num(0), num(0)], P, 0),
        Err(Error::NoConvergence)
    );
    assert_eq!(
        least_squares(&M::new(0, 3, vec![]), &[], P, 0).unwrap(),
        vec![num(0); 3]
    );
    assert_eq!(
        least_squares(&M::new(0, usize::MAX, vec![]), &[], P, 0),
        Err(Error::ResourceLimit)
    );
}

#[test]
fn penrose_identities() {
    use puremp::linalg::pseudoinverse;
    for a in [
        matrix(3, 2, &[1, 2, 2, 4, 3, 6]),
        matrix(2, 3, &[4, 1, -3, 2, 7, 4]),
        matrix(3, 3, &[1, 2, 3, -1, 6, 4, 7, 8, 9]),
        M::filled(num(0), 2, 4),
    ] {
        let b = pseudoinverse(&a, P, 24).unwrap();
        let ab = a.mul(&b);
        let ba = b.mul(&a);
        close(&ab.mul(&a), &a);
        close(&ba.mul(&b), &b);
        close(&ab, &ab.transpose());
        close(&ba, &ba.transpose());
    }
    assert_eq!(
        shape(&pseudoinverse(&M::new(usize::MAX, 0, vec![]), P, 0).unwrap()),
        (0, usize::MAX)
    );
}

#[test]
fn condition_and_rank_cutoff() {
    use puremp::linalg::{
        condition_number, condition_number_with_rcond, least_squares_with_rcond,
        pseudoinverse_with_rcond,
    };
    let a = diagonal(&[num(4), num(-1)]);
    assert_eq!(condition_number(&a, P, 0).unwrap(), num(4));
    assert!(
        condition_number(&matrix(2, 2, &[1, 2, 2, 4]), P, 12)
            .unwrap()
            .is_infinite()
    );
    let ill = diagonal(&[num(1), pow2(-5000)]);
    assert!(condition_number(&ill, P, 0).unwrap().is_infinite());
    assert_eq!(
        condition_number_with_rcond(&ill, P, 0, &num(0)).unwrap(),
        pow2(5000)
    );
    assert_eq!(
        pseudoinverse_with_rcond(&ill, P, 0, &num(0)).unwrap(),
        diagonal(&[num(1), pow2(5000)])
    );
    let x = least_squares_with_rcond(&a, &[num(4), num(3)], P, 0, &pow2(-2)).unwrap();
    assert_eq!(x, [num(1), num(0)]);
    for r in [num(-1), num(2), Float::nan(P), Float::infinity(P)] {
        assert_eq!(
            condition_number_with_rcond(&a, P, 0, &r),
            Err(Error::Domain)
        );
    }
    assert_eq!(
        condition_number(&matrix(0, 0, &[]), P, 0),
        Err(Error::Domain)
    );
}

#[test]
fn constant_fit_preserves_small_observation_across_cancellation() {
    let a = matrix(3, 1, &[1, 1, 1]);
    let b = [pow2(5000), num(1), -pow2(5000)];
    let x = puremp::linalg::least_squares(&a, &b, P, 0).unwrap();
    assert_eq!(x, [num(1) / num(3)]);
}

#[test]
fn lu_swaps_previous_multipliers_and_reuses_factors() {
    use puremp::linalg::lu;
    let a = matrix(3, 3, &[0, 2, 1, 3, 1, 2, 1, 5, 4]);
    let mut f = lu(&a, P).unwrap();
    assert_eq!(f.permutation, [1, 2, 0]);
    close(&f.l.mul(&f.u), &matrix(3, 3, &[3, 1, 2, 1, 5, 4, 0, 2, 1]));
    for (b, want) in [([7, 11, 23], [1, 2, 3]), ([1, 2, 4], [0, 0, 1])] {
        let x = f.solve(&b.map(num), P).unwrap();
        for (x, y) in x.iter().zip(want.map(num)) {
            assert_eq!(x.precision(), P);
            assert!((x - &y).abs() < pow2(-126));
        }
    }
    assert_eq!(f.solve(&[num(0)], P), Err(Error::Domain));
    let rhs = matrix(3, 2, &[7, 1, 11, 2, 23, 4]);
    let x = f.solve_matrix(&rhs, 97).unwrap();
    for j in 0..2 {
        let column = [0, 1, 2].map(|i| rhs.get(i, j).clone());
        assert_eq!(
            f.solve(&column, 97).unwrap(),
            [0, 1, 2].map(|i| x.get(i, j).clone())
        );
    }
    f.permutation[0] = 2;
    assert_eq!(f.solve(&[0, 1, 2].map(num), P), Err(Error::Domain));
    assert_eq!(f.solve_matrix(&rhs, P), Err(Error::Domain));
    #[cfg(feature = "parallel")]
    assert_eq!(f.solve_matrix_parallel(&rhs, P), Err(Error::Domain));
}

#[test]
fn cholesky_reconstruction_and_ill_scaled_solve() {
    use puremp::linalg::{cholesky, lu};
    let a = matrix(3, 3, &[4, 12, -16, 12, 37, -43, -16, -43, 98]);
    let c = cholesky(&a, P).unwrap();
    assert_eq!(c.l, matrix(3, 3, &[2, 0, 0, 6, 1, 0, -8, 5, 3]));
    assert_eq!(c.l.mul(&c.l.transpose()), a);
    assert_eq!(
        c.solve(&[-20, -43, 192].map(num), P).unwrap(),
        [1, 2, 3].map(num)
    );
    let d = [pow2(-5000), pow2(5000)];
    let a = diagonal(&d);
    assert_eq!(
        cholesky(&a, P).unwrap().solve(&d, P).unwrap(),
        [num(1), num(1)]
    );
    assert_eq!(lu(&a, P).unwrap().solve(&d, P).unwrap(), [num(1), num(1)]);
}

#[test]
fn direct_factor_errors_and_empty_inputs() {
    use puremp::linalg::{cholesky, lu};
    for a in [
        matrix(1, 2, &[1, 2]),
        matrix(2, 2, &[2, 2, 2, 2]),
        M::new(1, 1, vec![Float::nan(P)]),
    ] {
        assert_eq!(cholesky(&a, P), Err(Error::Domain));
        assert_eq!(lu(&a, P), Err(Error::Domain));
    }
    for a in [matrix(2, 2, &[2, 1, 0, 2]), matrix(2, 2, &[1, 2, 2, 1])] {
        assert_eq!(cholesky(&a, P), Err(Error::Domain));
    }
    let a = matrix(0, 0, &[]);
    assert!(cholesky(&a, P).unwrap().solve(&[], P).unwrap().is_empty());
    assert!(lu(&a, P).unwrap().solve(&[], P).unwrap().is_empty());
    assert_eq!(cholesky(&a, 0), Err(Error::Domain));
    assert_eq!(lu(&a, 0), Err(Error::Domain));
}

#[test]
fn verify_cancellation_before_accepting_or_rejecting_a_pivot() {
    use puremp::linalg::{cholesky, lu};
    // 1/3 is never exactly representable in binary. A rounded multiple
    // leaves a small nonzero remainder whose sign depends on precision.
    let a = matrix(2, 2, &[9, 3, 3, 1]);
    for p in [P, P + 1] {
        assert_eq!(lu(&a, p), Err(Error::Domain));
        assert_eq!(cholesky(&a, p), Err(Error::Domain));
    }
    let rank_two = matrix(3, 3, &[1, 2, 3, 4, 5, 6, 7, 8, 9]);
    assert_eq!(lu(&rank_two, P), Err(Error::Domain));

    // The determinant is +1, hidden in products of two 100-bit numbers.
    let m = pow2(100);
    let a = M::new(
        2,
        2,
        vec![&m + &num(1), m.clone(), &m + &num(2), &m + &num(1)],
    );
    let factors = lu(&a, P).unwrap();
    assert_eq!(factors.permutation, [1, 0]);
    assert_eq!(*factors.u.get(1, 1), num(-1) / (&m + &num(2)));

    // This positive pivot is many orders smaller than the original
    // entry. The rational fallback must restore the row scaling.
    let mut spd = matrix(2, 2, &[9, 3, 3, 1]);
    spd.set(1, 1, &num(1) + &pow2(-120));
    let c = cholesky(&spd, P).unwrap();
    assert_eq!(*c.l.get(1, 1), pow2(-60));
    assert_eq!(c.l.mul(&c.l.transpose()), spd);
}

#[test]
fn triangular_solves_match_scalar_rounding_and_signed_zeros() {
    use puremp::linalg::{Cholesky, Lu};
    let z = Float::neg_zero(P);
    let wide = Float::from_int(&Int::ONE.mul_2k(512).add(&Int::ONE), 513, Nearest);
    for p in [1, 53, 128, 257] {
        // Two rows give 32 + 2 guard bits. Round the RHS before
        // substitution and retain the individual scalar FMA steps.
        let w = p.max(P) + 34;
        for a in [z.clone(), num(0), num(3), num(-7), pow2(-1000)] {
            let l = M::new(2, 2, vec![num(1), num(0), a.clone(), num(3)]);
            let u = M::new(2, 2, vec![num(-5), a.clone(), num(0), num(1)]);
            let lu = Lu {
                l: l.clone(),
                u,
                permutation: vec![1, 0],
            };
            let ch = Cholesky { l };
            for b in [
                [z.clone(), z.clone()],
                [num(0), z.clone()],
                [num(-1), num(0)],
                [num(1), a.clone()],
                [wide.clone(), pow2(-1000)],
            ] {
                let y0 = b[0].round(w, Nearest);
                let y1 =
                    a.neg()
                        .fma(&y0, &b[1].round(w, Nearest), w, Nearest)
                        .div(&num(3), w, Nearest);
                let check = |got: Vec<Float>, d0: Float, d1: Float| {
                    let x1 = y1.div(&d1, w, Nearest);
                    let x0 = a.neg().fma(&x1, &y0, w, Nearest).div(&d0, w, Nearest);
                    for (v, want) in got.iter().zip([x0, x1]) {
                        assert_eq!(
                            v.to_exact_string(),
                            want.round(p, Nearest).to_exact_string()
                        );
                    }
                };
                check(ch.solve(&b, p).unwrap(), num(1), num(3));
                let [b0, b1] = b;
                check(lu.solve(&[b1, b0], p).unwrap(), num(-5), num(1));
            }
        }
    }
}

#[test]
fn direct_factors_preserve_zero_signs_and_input_checks() {
    use puremp::linalg::{cholesky, lu};

    // No lower-row update is needed. Keep the upper off-diagonal
    // negative zero through both changes of precision during LU.
    let a = M::new(2, 2, vec![num(1), Float::neg_zero(300), num(0), num(1)]);
    let f = lu(&a, 72).unwrap();
    let z = f.u.get(0, 1);
    assert!(z.is_zero() && z.is_sign_negative());
    assert_eq!(z.precision(), 72);

    // Direct solves work at the maximum stored precision, including
    // zeros. Validate all entries before reporting an exponent error.
    let mut a = matrix(2, 2, &[1, 0, 0, 1]);
    a.set(0, 1, Float::zero(1 << 30));
    assert_eq!(lu(&a, P), Err(Error::ResourceLimit));
    assert_eq!(cholesky(&a, P), Err(Error::ResourceLimit));
    a.set(0, 1, pow2(1 << 59));
    assert_eq!(lu(&a, P), Err(Error::Overflow));
    assert_eq!(cholesky(&a, P), Err(Error::Overflow));
    a.set(1, 1, Float::nan(P));
    assert_eq!(lu(&a, P), Err(Error::Domain));
    assert_eq!(cholesky(&a, P), Err(Error::Domain));
}

#[test]
fn cancellation_split_between_rotations() {
    // Column three is -2 times column one plus 3 times column two.
    // Repeated sweeps used to shrink it without reaching orthogonality.
    let a = matrix(3, 3, &[1, 0, -2, 0, 1, 3, -4, 0, 8]);
    let d = svd(&a, 117, 16).unwrap();
    assert!(d.singular_values[2].is_zero());
    assert_eq!(d.rank(117).unwrap(), 2);
    assert_eq!(
        puremp::singular_values(&a, 117, 16).unwrap(),
        d.singular_values
    );
    #[cfg(feature = "parallel")]
    assert_eq!(puremp::svd_parallel(&a, 117, 16).unwrap(), d);

    // Adding an independent row must prevent deflation even though
    // the old components still cancel over many sweeps. The unit
    // null vector has last coordinate 1 / sqrt(14).
    let mut b = matrix(4, 3, &[1, 0, -2, 0, 1, 3, -4, 0, 8, 0, 0, 0]);
    b.set(3, 2, pow2(-3000));
    let s = puremp::singular_values(&b, 117, 64).unwrap();
    let scaled = s[2].checked_ldexp(3000).unwrap();
    let expected = num(1).checked_sqrt_ratio(&num(14), 117, Nearest).unwrap();
    assert_eq!(scaled, expected);
}
