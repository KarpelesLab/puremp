//! Sparse operations cross-checked against the dense containers.
#![cfg(feature = "sparse")]

use puremp::{Int, Matrix, ModInt, Poly, Rational, SparseMatrix, SparsePoly};

#[test]
fn repeated_entries_and_extreme_shapes() {
    let mut a = SparseMatrix::new(
        usize::MAX,
        usize::MAX,
        [
            (0, 1, Int::ONE),
            (0, 1, Int::MINUS_ONE),
            (usize::MAX - 1, 3, Int::from(2)),
            (2, 2, Int::ZERO),
            (usize::MAX - 1, 3, Int::from(5)),
        ],
    );
    assert_eq!(a.nnz(), 1);
    assert_eq!(a.get(0, 1), None);
    let product = a.transpose().mul(&a);
    assert_eq!(product.nnz(), 1);
    assert_eq!(product.get(3, 3), Some(&Int::from(49)));
    a.set(usize::MAX - 1, 3, Int::ZERO);
    assert_eq!(a.nnz(), 0);
    assert!(SparseMatrix::try_new(1, 2, [(0, 2, Int::ZERO)]).is_none());
    let empty = SparseMatrix::<Int>::zeros(2, 0);
    assert_eq!(empty.mul_vec_like(&[], &Int::ONE), [Int::ZERO, Int::ZERO]);
    assert_eq!(
        empty.mul(&empty.transpose()).to_dense(),
        Matrix::zeros(2, 2)
    );
}

#[test]
fn sparse_dense_matrix_products() {
    for (m, k, n) in [(3, 4, 5), (1, 1, 1), (5, 11, 3), (20, 27, 31)] {
        let make = |rows, cols| {
            Matrix::new(
                rows,
                cols,
                (0..rows * cols)
                    .map(|i| {
                        if (i * i + 3 * i + 1) % 7 < 3 {
                            Int::from(i % 11).sub(&Int::from(5))
                        } else {
                            Int::ZERO
                        }
                    })
                    .collect(),
            )
        };
        let (a, b) = (make(m, k), make(k, n));
        let (s, t) = (SparseMatrix::from_dense(&a), SparseMatrix::from_dense(&b));
        assert_eq!(s.to_dense(), a);
        assert_eq!(s.mul(&t).to_dense(), a.mul(&b));
        assert_eq!(s.try_mul(&t).unwrap().to_dense(), a.mul(&b));
        assert_eq!(s.mul_dense(&b), Some(a.mul(&b)));
        assert_eq!(a.mul_sparse(&t), Some(a.mul(&b)));
        assert_eq!(s.add(&s).to_dense(), a.add(&a));
        assert_eq!(s.sub(&s).nnz(), 0);
        assert_eq!(t.transpose().to_dense(), b.transpose());
        let x = make(k, 1);
        assert_eq!(s.mul_vec(x.as_slice()), a.mul(&x).as_slice());
    }
}

#[test]
fn modulus_and_zero_divisors() {
    let v = |n: i32| ModInt::new(Int::from(n), Int::from(6));
    let a = SparseMatrix::new(1, 1, [(0, 0, v(2))]);
    let b = SparseMatrix::new(1, 1, [(0, 0, v(3))]);
    assert_eq!(
        a.mul(&b).to_dense_like(&v(1)),
        Matrix::new(1, 1, vec![v(0)])
    );
    let f = SparsePoly::new([(2, v(3)), (1, v(2))]);
    assert_eq!(f.derivative(), SparsePoly::new([(0, v(2))]));
    assert_eq!(f.mul(&f).to_dense(), f.to_dense().mul(&f.to_dense()));
}

#[test]
fn powers_and_gaps() {
    let f = SparsePoly::new([
        (usize::MAX, Int::ONE),
        (2, Int::from(3)),
        (2, Int::from(-3)),
    ]);
    assert_eq!(f.nnz(), 1);
    assert_eq!(f.eval(&Int::MINUS_ONE), Int::MINUS_ONE);
    assert_eq!(
        f.derivative().coeff(usize::MAX - 1),
        Some(&Int::from(usize::MAX))
    );
    assert_eq!(SparsePoly::<Int>::zero().degree(), None);
    assert_eq!(SparsePoly::<Int>::zero().eval(&Int::from(5)), Int::ZERO);
}

#[test]
#[should_panic(expected = "exponent overflow")]
fn overflow_does_not_wrap() {
    let f = SparsePoly::new([(usize::MAX, Int::ONE)]);
    f.mul(&f);
}

#[test]
fn sparse_dense_polynomial_division() {
    for n in 0..20 {
        let f = SparsePoly::new([
            (n, Rational::from(3)),
            (7, Rational::from(-1)),
            (0, Rational::from(4)),
        ]);
        let g = SparsePoly::new([(3, Rational::from(2)), (1, Rational::from(-3))]);
        let (a, b) = (f.to_dense(), g.to_dense());
        assert_eq!(SparsePoly::from_dense(&a), f);
        assert_eq!(f.derivative().to_dense(), a.derivative());
        assert_eq!(f.eval(&Rational::from(-2)), a.eval(&Rational::from(-2)));
        let (q, r) = f.div_rem(&g);
        assert_eq!((q.to_dense(), r.to_dense()), a.div_rem(&b));
        assert_eq!(q.mul(&g).add(&r), f);
        assert_eq!(f.sub(&f).to_dense(), Poly::zero());
    }
}

#[test]
fn mixed_products_zero_divisors_and_large_shapes() {
    let a = SparseMatrix::<Int>::zeros(usize::MAX, 0);
    assert_eq!(a.mul_dense(&Matrix::new(0, 2, vec![])), None);
    assert_eq!(a.try_mul(&SparseMatrix::zeros(1, 0)), None);
    assert_eq!(a.mul_dense(&Matrix::zeros(1, 1)), None);
    assert_eq!(Matrix::<Int>::zeros(1, 1).mul_sparse(&a), None);
    let v = |n: i32| ModInt::new(Int::from(n), Int::from(6));
    let s = SparseMatrix::new(20, 2, (0..40).map(|k| (k / 2, k % 2, v(2))));
    let t = SparseMatrix::new(2, 1, [(0, 0, v(1)), (1, 0, v(2))]);
    let product = s.try_mul(&t).unwrap();
    assert_eq!(product.nnz(), 0);
    let dense = product.to_dense_like(&v(0));
    assert_eq!(
        s.mul_dense_like(&t.to_dense_like(&v(0)), &v(0)).unwrap(),
        dense
    );
    assert_eq!(
        s.to_dense_like(&v(0)).mul_sparse_like(&t, &v(0)).unwrap(),
        dense
    );
}

#[cfg(feature = "float")]
mod iterative {
    use puremp::{
        Error, Float, Int,
        RoundingMode::Nearest,
        SparseMatrix,
        sparse::{bicgstab, conjugate_gradient},
    };
    const P: u64 = 128;
    fn f(x: i64) -> Float {
        Float::from_int(&Int::from(x), P, Nearest)
    }
    fn pow(e: i64) -> Float {
        Float::from_int_exp(&Int::ONE, e, P, Nearest)
    }
    #[test]
    fn cg_preserves_scaling_and_checks_symmetry() {
        let a = SparseMatrix::new(3, 3, [(0, 0, pow(4000)), (1, 1, pow(-4000)), (2, 2, f(7))]);
        let b = [pow(4001), -pow(-4000), f(21)];
        let result = conjugate_gradient(&a, &b, P, &pow(-105), 1).unwrap();
        assert_eq!(result.iterations, 1);
        assert_eq!(result.solution, [2, -1, 3].map(f));
        assert!(result.residual.is_zero());
        let a = SparseMatrix::new(2, 2, [(0, 0, f(2)), (0, 1, f(1)), (1, 1, f(1))]);
        assert_eq!(
            conjugate_gradient(&a, &b[..2], P, &pow(-105), 10),
            Err(Error::Domain)
        );
    }
    #[test]
    fn krylov_solvers_check_the_rounded_residual() {
        let n = 18;
        let mut a = SparseMatrix::zeros(n, n);
        for i in 0..n {
            a.set(i, i, f(4));
            if i != 0 {
                a.set(i - 1, i, f(-1));
                a.set(i, i - 1, f(-1));
            }
        }
        let x: Vec<_> = (0..n).map(|i| f((i as i64 % 5) - 2)).collect();
        for solve in [conjugate_gradient, bicgstab] {
            let b = a.mul_vec(&x);
            let result = solve(&a, &b, P, &pow(-110), 30).unwrap();
            assert!(result.residual <= pow(-110));
            for (actual, expected) in result.solution.iter().zip(&x) {
                assert_eq!(actual.precision(), P);
                assert!((actual - expected).abs() < pow(-106));
            }
            assert_eq!(solve(&a, &b, P, &pow(-110), 1), Err(Error::NoConvergence));
            assert_eq!(
                solve(&a, &vec![f(0); n], P, &pow(-110), 0)
                    .unwrap()
                    .iterations,
                0
            );
            // Alter a single off-diagonal for the nonsymmetric solve.
            a.set(0, 1, f(2));
        }
        let a = SparseMatrix::new(1, 1, [(0, 0, f(3))]);
        for solve in [conjugate_gradient, bicgstab] {
            assert_eq!(
                solve(&a, &[f(1)], 8, &pow(-100), 3),
                Err(Error::NoConvergence)
            );
            assert_eq!(solve(&a, &[], P, &pow(-100), 3), Err(Error::Domain));
            assert_eq!(
                solve(&a, &[Float::nan(P)], P, &pow(-100), 3),
                Err(Error::Domain)
            );
            assert_eq!(solve(&a, &[f(0)], P, &f(0), 3), Err(Error::Domain));
            assert_eq!(
                solve(&a, &[f(0)], 1 << 30, &f(1), 3),
                Err(Error::ResourceLimit)
            );
        }
    }
}
