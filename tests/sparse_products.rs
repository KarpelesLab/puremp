//! Correctly rounded sparse products and repeated matrix solves.
#![cfg(all(feature = "sparse", feature = "float"))]
use puremp::{
    Error, Float, Matrix,
    RoundingMode::*,
    SparseMatrix as S,
    sparse::{SparseRefiner, sparse_cholesky, sparse_lu, sparse_solve_refined},
};
fn f(x: f64) -> Float {
    Float::from_f64(x, 96, Nearest)
}

#[test]
fn sparse_products_round_once_across_large_gaps() {
    let a = S::new(
        2,
        3,
        [
            (0, 0, f(1e100)),
            (0, 1, f(1.)),
            (0, 2, f(-1e100)),
            (1, 0, f(-3.)),
            (1, 2, f(3.)),
        ],
    );
    let b = S::new(3, usize::MAX, (0..3).map(|i| (i, usize::MAX - 1, f(1.))));
    for m in [
        Nearest,
        TowardZero,
        TowardNegative,
        TowardPositive,
        AwayFromZero,
    ] {
        let c = a.checked_mul(&b, 53, m).unwrap();
        assert_eq!(c.nnz(), 1);
        let v = c.get(0, usize::MAX - 1).unwrap();
        assert_eq!(v.precision(), 53);
        assert_eq!(*v, f(1.));
        assert_eq!(
            a.checked_mul_vec(&[f(1.), f(1.), f(1.)], 53, m).unwrap(),
            [f(1.), f(0.)]
        );
    }
    let c = S::new(1, 1, [(0, 0, f(1.25))]);
    let u = c.checked_mul(&c, 3, TowardPositive).unwrap();
    assert_eq!(*u.get(0, 0).unwrap(), f(1.75));
    let d = c.checked_mul(&c, 3, TowardNegative).unwrap();
    assert_eq!(*d.get(0, 0).unwrap(), f(1.5));
    assert_eq!(c.checked_mul(&b, 53, Nearest), Err(Error::Domain));
    assert_eq!(
        c.checked_mul_vec(&[Float::nan(53)], 53, Nearest),
        Err(Error::Domain)
    );
    assert_eq!(
        S::zeros(2, 0).checked_mul_vec(&[], 64, Nearest).unwrap(),
        [f(0.), f(0.)]
    );
    assert_eq!(
        S::zeros(usize::MAX, 0).checked_mul_vec(&[], 64, Nearest),
        Err(Error::ResourceLimit)
    );
}

#[test]
fn reusable_sparse_solves() {
    let a = S::new(
        2,
        2,
        [(0, 0, f(4.)), (0, 1, f(2.)), (1, 0, f(2.)), (1, 1, f(5.))],
    );
    let rhs = Matrix::new(2, 2, [4., 2., 2., 5.].map(f).to_vec());
    let id = Matrix::identity_like(&f(1.), 2);
    let lu = sparse_lu(&a, 96).unwrap();
    assert_eq!(lu.solve_matrix(&rhs, 96).unwrap(), id);
    assert_eq!(
        sparse_cholesky(&a, 96)
            .unwrap()
            .solve_matrix(&rhs, 96)
            .unwrap(),
        id
    );
    assert_eq!(
        lu.solve_matrix(&Matrix::new(2, 0, vec![]), 96)
            .unwrap()
            .cols(),
        0
    );
    assert_eq!(
        lu.solve_matrix(&Matrix::new(3, 0, vec![]), 96),
        Err(Error::Domain)
    );
    let plan = SparseRefiner::new(&a, 32).unwrap();
    for b in [[f(3.), f(7.)], [f(-4.), f(11.)]] {
        let r = plan.solve(&b, 96, 4).unwrap();
        assert_eq!(a.checked_mul_vec(&r.solution, 96, Nearest).unwrap(), b);
        assert!(r.residual_bound.is_zero());
        assert_eq!(r, sparse_solve_refined(&a, &b, 96, 4).unwrap());
    }
    assert_eq!(plan.solve(&[], 96, 4), Err(Error::Domain));
}
