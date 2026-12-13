//! Restarted flexible GMRES, sparse direct solves and preconditioners.
#![cfg(all(feature = "sparse", feature = "float"))]
use puremp::{
    Error, Float,
    RoundingMode::Nearest,
    SparseMatrix,
    sparse::{Jacobi, gmres, gmres_preconditioned, ilu0, sparse_lu},
};
fn f(x: f64) -> Float {
    Float::from_f64(x, 128, Nearest)
}
fn mat(n: usize, data: &[(usize, usize, f64)]) -> SparseMatrix<Float> {
    SparseMatrix::new(n, n, data.iter().map(|&(i, j, z)| (i, j, f(z))))
}
fn verify(x: &[Float], expected: &[Float]) {
    assert_eq!(x.len(), expected.len());
    for (v, w) in x.iter().zip(expected) {
        assert!((v - w).abs() < f(1e-26));
    }
}
#[test]
fn pivoted_solve_reuses_factors() {
    let a = mat(
        4,
        &[
            (0, 1, 3.),
            (0, 3, -1.),
            (1, 0, 1.),
            (1, 2, 2.),
            (2, 0, -7.),
            (2, 3, 1.),
            (3, 1, -4.),
            (3, 2, 1.),
        ],
    );
    let lu = sparse_lu(&a, 128).unwrap();
    assert_eq!(lu.permutation()[0], 2);
    for x in [[1., 2., 3., -1.], [0., -2., 1., -4.]] {
        let x = x.map(f);
        let b = a.mul_vec(&x);
        verify(&lu.solve(&b, 128).unwrap(), &x);
        let out = gmres(&a, &b, 128, &f(1e-30), 4, 4).unwrap();
        verify(&out.solution, &x);
        assert!(out.residual <= f(1e-30));
    }
    assert_eq!(ilu0(&a, 128), Err(Error::NoConvergence));
    assert_eq!(Jacobi::new(&a), Err(Error::Domain));
    assert_eq!(lu.solve(&[], 128), Err(Error::Domain));
}

#[test]
fn restart_and_precondition() {
    let a = mat(
        4,
        &[
            (0, 0, 4.),
            (0, 1, -2.),
            (1, 1, 7.),
            (1, 3, 2.),
            (2, 0, -1.),
            (2, 2, 5.),
            (3, 3, 4.),
        ],
    );
    let x = [1., -2., 0., 4.].map(f);
    let b = a.mul_vec(&x);
    let jacobi = Jacobi::new(&a).unwrap();
    let ilu = ilu0(&a, 128).unwrap();
    assert!(
        ilu.packed()
            .entries()
            .all(|(i, j, _)| a.get(i, j).is_some())
    );
    let tol = f(1e-27);
    let out = gmres(&a, &b, 128, &tol, 200, 2).unwrap();
    assert!(out.iterations > 2);
    verify(&out.solution, &x);
    let out = gmres_preconditioned(&a, &b, 128, &tol, 4, 4, |z, p| jacobi.solve(z, p)).unwrap();
    verify(&out.solution, &x);
    let out = gmres_preconditioned(&a, &b, 128, &tol, 4, 4, |z, p| ilu.solve(z, p)).unwrap();
    verify(&out.solution, &x);
    let exact = sparse_lu(&a, 192).unwrap();
    let out = gmres_preconditioned(&a, &b, 128, &tol, 1, 1, |z, p| exact.solve(z, p)).unwrap();
    verify(&out.solution, &x);
    assert_eq!(out.iterations, 1);
    assert_eq!(gmres(&a, &b, 128, &tol, 1, 1), Err(Error::NoConvergence));
    assert_eq!(gmres(&a, &b, 128, &tol, 0, 0), Err(Error::Domain));
    assert_eq!(
        gmres_preconditioned(&a, &b, 128, &tol, 1, 1, |_, _| Ok(vec![])),
        Err(Error::Domain)
    );
    assert_eq!(
        gmres_preconditioned(&a, &b, 128, &tol, 1, 1, |_, _| Err(Error::Overflow)),
        Err(Error::Overflow)
    );
}

#[test]
fn cancellation_singularity_and_boundaries() {
    let a = mat(2, &[(0, 0, 3.), (0, 1, 3.), (1, 0, 1.), (1, 1, 1.)]);
    assert_eq!(sparse_lu(&a, 128), Err(Error::NoConvergence));
    assert_eq!(ilu0(&a, 128), Err(Error::NoConvergence));
    let zero = mat(2, &[]);
    assert_eq!(
        gmres(&zero, &[f(1.), f(1.)], 128, &f(1e-9), 2, 1),
        Err(Error::NoConvergence)
    );
    assert_eq!(
        gmres(&zero, &[f(0.), f(0.)], 128, &f(1e-9), 0, 1)
            .unwrap()
            .iterations,
        0
    );
    let empty = mat(0, &[]);
    assert!(
        sparse_lu(&empty, 128)
            .unwrap()
            .solve(&[], 128)
            .unwrap()
            .is_empty()
    );
    let huge = mat(usize::MAX, &[]);
    assert_eq!(sparse_lu(&huge, 128), Err(Error::NoConvergence));
}

#[test]
fn sparse_random_permutations() {
    let mut seed = 41u64;
    let mut next = || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed
    };
    for n in 1..=18 {
        let mut permutation: Vec<_> = (0..n).collect();
        for i in 0..n {
            permutation.swap(i, next() as usize % n);
        }
        let mut data = vec![];
        for (i, &row) in permutation.iter().enumerate() {
            for j in 0..n {
                if i == j {
                    data.push((row, j, 40.));
                } else if next() % 5 == 0 {
                    data.push((row, j, (next() % 7) as f64 - 3.));
                }
            }
        }
        let a = mat(n, &data);
        let x = (0..n).map(|i| f(i as f64)).collect::<Vec<_>>();
        let lu = sparse_lu(&a, 128).unwrap();
        verify(&lu.solve(&a.mul_vec(&x), 128).unwrap(), &x);
    }
}
