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
