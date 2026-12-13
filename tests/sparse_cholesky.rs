//! Sparse Cholesky, incomplete factors and symmetric preconditioners.
#![cfg(all(feature = "sparse", feature = "float"))]
use puremp::{
    Error, Float,
    RoundingMode::Nearest,
    SparseMatrix,
    sparse::{Ssor, conjugate_gradient_preconditioned as pcg, ichol0, sparse_cholesky},
};
const P: u64 = 144;
fn f(x: f64) -> Float {
    Float::from_f64(x, P, Nearest)
}
fn mat(n: usize, data: &[(usize, usize, f64)]) -> SparseMatrix<Float> {
    SparseMatrix::new(n, n, data.iter().map(|&(i, j, x)| (i, j, f(x))))
}
fn near(x: &[Float], y: &[Float]) {
    assert_eq!(x.len(), y.len());
    for (x, y) in x.iter().zip(y) {
        assert!((x - y).abs() < f(1e-34));
    }
}
#[test]
fn fill_and_dropped_entries() {
    let a = mat(
        3,
        &[
            (0, 0, 4.),
            (1, 1, 3.),
            (2, 2, 3.),
            (0, 1, 1.),
            (0, 2, 2.),
            (1, 0, 1.),
            (2, 0, 2.),
        ],
    );
    let full = sparse_cholesky(&a, P).unwrap();
    let ic = ichol0(&a, P).unwrap();
    assert_eq!(full.lower().nnz(), 6);
    assert_eq!(ic.lower().nnz(), 5);
    assert!(ic.lower().get(2, 1).is_none());
    let reconstructed = full.lower().mul(&full.lower().transpose());
    let dense = |m: &SparseMatrix<Float>| m.to_dense_like(&f(1.));
    near(dense(&reconstructed).as_slice(), dense(&a).as_slice());
    for x in [[3., -1., 2.], [0., 1., 3.]] {
        let x = x.map(f);
        let b = a.mul_vec(&x);
        near(&full.solve(&b, P).unwrap(), &x);
        let sol = pcg(&a, &b, P, &f(1e-34), 3, |v, p| ic.solve(v, p)).unwrap();
        near(&sol.solution, &x);
        let s = Ssor::new(&a, &f(1.25)).unwrap();
        let sol = pcg(&a, &b, P, &f(1e-34), 3, |v, p| s.solve(v, p)).unwrap();
        near(&sol.solution, &x);
    }
}
#[test]
fn narrow_band_and_sparse_storage() {
    let n = 1536;
    let mut a = SparseMatrix::zeros(n, n);
    for i in 0..n {
        a.set(i, i, f(4.));
        if i > 0 {
            a.set(i, i - 1, f(-1.));
            a.set(i - 1, i, f(-1.));
        }
    }
    let ic = ichol0(&a, P).unwrap();
    assert_eq!(ic.lower().nnz(), 2 * n - 1);
    let x = vec![f(1.); n];
    let b = a.mul_vec(&x);
    let sol = pcg(&a, &b, P, &f(1e-34), 1, |v, p| ic.solve(v, p)).unwrap();
    near(&sol.solution, &x);
}
#[test]
fn ssor_scaling_and_failures() {
    let a = mat(2, &[(0, 0, 2.), (1, 1, 4.), (1, 0, 1.), (0, 1, 1.)]);
    // ω(2-ω) M = (D+ωL) D⁻¹ (D+ωLᵀ) = [[2,1/2],[1/2,33/8]]
    let s = Ssor::new(&a, &f(0.5)).unwrap();
    near(&s.solve(&[f(5.), f(9.25)], P).unwrap(), &[f(1.5), f(1.5)]);
    assert_eq!(s.solve(&[], P), Err(Error::Domain));
    for x in [0., 2., -0.125, f64::NAN] {
        assert_eq!(Ssor::new(&a, &f(x)), Err(Error::Domain));
    }
    for err in [vec![], vec![f(f64::NAN), f(1.)], vec![f(-1.), f(-1.)]] {
        assert_eq!(
            pcg(&a, &[f(1.), f(1.)], P, &f(1e-34), 1, |_, _| Ok(err.clone())),
            Err(Error::Domain)
        );
    }
    assert_eq!(
        pcg(&a, &[f(1.), f(1.)], P, &f(1e-34), 1, |_, _| Err(
            Error::Overflow
        )),
        Err(Error::Overflow)
    );
    assert_eq!(
        pcg(&a, &[f(1.), f(1.)], P, &f(1e-34), 0, |_, _| panic!()),
        Err(Error::NoConvergence)
    );
}
#[test]
fn pivots_and_validation() {
    let singular = mat(2, &[(0, 0, 3.), (0, 1, 3.), (1, 0, 3.), (1, 1, 3.)]);
    assert!(sparse_cholesky(&singular, P).is_err());
    let indefinite = mat(2, &[(0, 0, 1.), (0, 1, 2.), (1, 0, 2.), (1, 1, 1.)]);
    assert_eq!(sparse_cholesky(&indefinite, P), Err(Error::Domain));
    assert_eq!(ichol0(&indefinite, P), Err(Error::NoConvergence));
    for invalid in [
        SparseMatrix::zeros(usize::MAX, usize::MAX),
        SparseMatrix::zeros(2, 1),
        mat(2, &[(0, 0, 1.), (1, 1, 3.), (1, 0, 1.)]),
        mat(1, &[(0, 0, f64::INFINITY)]),
    ] {
        assert_eq!(sparse_cholesky(&invalid, P), Err(Error::Domain));
        assert_eq!(Ssor::new(&invalid, &f(1.)), Err(Error::Domain));
    }
    let empty = mat(0, &[]);
    assert!(ichol0(&empty, P).unwrap().solve(&[], P).unwrap().is_empty());
}
