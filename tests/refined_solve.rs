//! Check both bounds against exact rational solves and residuals.
#![cfg(feature = "linalg")]

use puremp::{
    Error, Float, Int, Matrix, Rational,
    RoundingMode::Nearest,
    linalg::{RefinedSolution, solve_refined},
};

fn f(n: i32) -> Float {
    Float::from_int(&Int::from(n), 96, Nearest)
}
fn power(k: i64) -> Float {
    Float::from_int_exp(&Int::ONE, k, 96, Nearest)
}
fn q(x: &Float) -> Rational {
    x.to_rational().unwrap()
}
fn verify(a: &Matrix<Float>, b: &[Float], s: &RefinedSolution, bits: u64) {
    let aq = Matrix::new(a.rows(), a.cols(), a.as_slice().iter().map(q).collect());
    let bq: Vec<_> = b.iter().map(q).collect();
    let x = aq.solve(&bq).unwrap();
    assert_eq!(s.solution.len(), x.len());
    assert_eq!(s.error_bound.precision(), bits);
    assert_eq!(s.residual_bound.precision(), bits);
    for i in 0..x.len() {
        assert_eq!(s.solution[i].precision(), bits);
        let delta = x[i].sub(&q(&s.solution[i])).abs();
        assert!(delta <= q(&s.error_bound));
        let r = s
            .solution
            .iter()
            .enumerate()
            .fold(bq[i].clone(), |r, (j, v)| r.sub(&aq.get(i, j).mul(&q(v))));
        assert!(r.abs() <= q(&s.residual_bound));
    }
}
#[test]
fn badly_scaled_and_pivoted() {
    let scale = power(-4096);
    let a = Matrix::new(2, 2, vec![&scale * &f(3), &scale * &f(-1), f(-7), f(9)]);
    let b = [scale, f(4)];
    for bits in [1, 24, 53, 96, 128] {
        let s = solve_refined(&a, &b, bits, 4).unwrap();
        verify(&a, &b, &s, bits);
        assert!(s.error_bound < power(2 - bits as i64));
    }
}
#[test]
fn correction_restores_lost_digits() {
    // A rounded 1/3 multiplier loses about 60 bits to cancellation.
    let a = Matrix::new(2, 2, vec![f(3), f(3), f(1), f(1) + power(-60)]);
    let b = [f(1), f(1) / f(3) + power(-61)];
    let before = solve_refined(&a, &b, 96, 0).unwrap();
    verify(&a, &b, &before, 96);
    let after = solve_refined(&a, &b, 96, 4).unwrap();
    verify(&a, &b, &after, 96);
    assert_eq!(before.iterations, 0);
    assert!((1..=4).contains(&after.iterations));
    assert!(after.error_bound < before.error_bound);
    assert!(after.error_bound < power(-94));
}
#[test]
fn exact_solution_empty_and_invalid_cases() {
    let a = Matrix::new(2, 2, [1, 2, 5, 1].map(f).to_vec());
    let b = [f(4), f(11)];
    let s = solve_refined(&a, &b, 96, 3).unwrap();
    assert_eq!(s.solution, [f(2), f(1)]);
    assert!(s.error_bound.is_zero() && s.residual_bound.is_zero());
    assert_eq!(s.iterations, 0);
    let empty = Matrix::new(0, 0, vec![]);
    assert!(
        solve_refined(&empty, &[], 64, 1)
            .unwrap()
            .solution
            .is_empty()
    );
    assert_eq!(solve_refined(&a, &b, 0, 1), Err(Error::Domain));
    assert_eq!(solve_refined(&a, &[], 96, 1), Err(Error::Domain));
    assert_eq!(
        solve_refined(&a, &[f(0), Float::nan(96)], 96, 1),
        Err(Error::Domain)
    );
    assert_eq!(solve_refined(&a, &b, 1 << 29, 1), Err(Error::ResourceLimit));
    let singular = Matrix::new(2, 2, [3, 1, 6, 2].map(f).to_vec());
    assert_eq!(solve_refined(&singular, &b, 96, 1), Err(Error::Domain));
}
#[test]
fn random_systems_at_low_precision() {
    let mut seed = 73_u64;
    let mut entry = || {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
        ((seed >> 45) % 23) as i32 - 11
    };
    for n in 1..=8 {
        let a = Matrix::new(
            n,
            n,
            (0..n * n)
                .map(|k| f(entry() + if k % (n + 1) == 0 { 100 } else { 0 }))
                .collect(),
        );
        let b: Vec<_> = (0..n).map(|_| f(entry())).collect();
        let s = solve_refined(&a, &b, 13, 2).unwrap();
        verify(&a, &b, &s, 13);
    }
}

#[test]
fn wide_residuals_and_mixed_sign_margin() {
    // Perturb every nonzero entry below a single limb. Cancellation
    // in the residual and both signs in the approximate inverse must
    // retain their directed bounds.
    let wide = |k: i32| {
        let n = Int::from(k).mul_2k(190).add(&Int::ONE);
        Float::from_int_exp(&n, -190, 203, Nearest)
    };
    let a = Matrix::new(3, 3, [9, -2, 3, 2, 7, -1, -3, 1, 11].map(wide).to_vec());
    let b = [7, -5, 3].map(wide);
    for p in [53, 129, 256] {
        let answer = solve_refined(&a, &b, p, 2).unwrap();
        verify(&a, &b, &answer, p);
        assert!(answer.error_bound < power(3 - p as i64));
    }
}
