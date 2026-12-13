//! Krylov subspace and exact residual checks.
#![cfg(all(feature = "float", feature = "sparse"))]
use puremp::{Error, Float, RoundingMode::Nearest, SparseMatrix, sparse::*};
fn f(x: f64) -> Float {
    Float::from_f64(x, 96, Nearest)
}
#[test]
fn rectangular_inconsistent_and_wide() {
    for solve in [lsqr, lsmr] {
        let tol = f(1e-24);
        let a = SparseMatrix::new(
            3,
            2,
            [(0, 0, f(1.)), (1, 1, f(2.)), (2, 0, f(1.)), (2, 1, f(2.))],
        );
        let b = [f(0.), f(3.), f(6.)];
        let x = solve(&a, &b, 96, &tol, 2).unwrap();
        assert_eq!(x.solution, [f(1.), f(2.)]);
        assert!(x.normal_residual <= tol);
        assert!((x.residual - f(3.).sqrt(96, Nearest)).abs() < tol);
        assert_eq!(x.iterations, 2);
        let t = a.transpose();
        let y = solve(&t, &[f(4.), f(10.)], 96, &tol, 2).unwrap();
        assert_eq!(y.solution, [f(1.), f(2.), f(3.)]);
        assert_eq!(solve(&a, &b, 96, &tol, 1), Err(Error::NoConvergence));
        assert_eq!(solve(&a, &b, 0, &tol, 1), Err(Error::Domain));
        assert_eq!(solve(&a, &b, 96, &f(0.), 1), Err(Error::Domain));
        assert_eq!(solve(&a, &[], 96, &tol, 1), Err(Error::Domain));
        let z = SparseMatrix::zeros(3, 4);
        let y = solve(&z, &b, 96, &tol, 0).unwrap();
        assert_eq!(y.solution, vec![f(0.); 4]);
    }
}

#[test]
fn sparse_refinement_bounds_exact_residual() {
    let a = SparseMatrix::new(
        2,
        2,
        [(0, 0, f(3.)), (0, 1, f(1.)), (1, 0, f(5.)), (1, 1, f(4.))],
    );
    let b = [f(1.), f(0.)];
    let x = sparse_solve_refined(&a, &b, 8, 4).unwrap();
    assert!(x.iterations <= 4);
    assert_eq!(x.solution[0].precision(), 8);
    for (i, y) in b.iter().enumerate() {
        let r = a.row(i).fold(y.to_rational().unwrap(), |r, (j, v)| {
            r - v.to_rational().unwrap() * x.solution[j].to_rational().unwrap()
        });
        assert!(r.abs() <= x.residual_bound.to_rational().unwrap());
    }
    assert!(sparse_solve_refined(&a, &[], 8, 4).is_err());
    assert!(
        sparse_solve_refined(&a, &[f(3.), f(5.)], 96, 3)
            .unwrap()
            .residual_bound
            < f(1e-32)
    );
}

#[test]
fn rank_deficiency_and_tight_tolerance() {
    // Column 3 duplicates column 0. The minimum-norm solution splits
    // the coefficient between the two copies.
    let a = SparseMatrix::new(
        4,
        4,
        [
            (0, 0, f(2.)),
            (0, 3, f(2.)),
            (0, 1, f(1.)),
            (1, 1, f(2.)),
            (1, 2, f(-1.)),
            (2, 2, f(4.)),
            (3, 0, f(1.)),
            (3, 3, f(1.)),
        ],
    );
    for solve in [lsqr, lsmr] {
        let r = solve(&a, &[f(7.), f(8.), f(-8.), f(2.)], 96, &f(1e-22), 3).unwrap();
        assert_eq!(r.solution, [f(1.), f(3.), f(-2.), f(1.)]);
        let a = SparseMatrix::new(1, 1, [(0, 0, f(3.))]);
        assert_eq!(
            solve(&a, &[f(1.)], 3, &f(1e-22), 4),
            Err(Error::NoConvergence)
        );
    }
}
