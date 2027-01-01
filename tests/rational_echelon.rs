//! Exact rectangular elimination, rank, solution spaces and zero dimensions.
#![cfg(all(feature = "rational", feature = "matrix"))]

use puremp::{FieldMatrix, Int, Matrix, Rational as Q};
type M = Matrix<Q>;

fn ints(rows: usize, cols: usize, xs: &[i64]) -> M {
    Matrix::new(rows, cols, xs.iter().copied().map(Q::from).collect())
}

#[test]
fn inconsistent_and_underdetermined_systems() {
    let a = ints(3, 4, &[0, 0, 2, 4, 0, 1, 2, 3, 0, 2, 4, 6]);
    let b = ints(3, 2, &[4, 2, 1, 2, 2, 4]);
    let (r, p) = a.rref();
    assert_eq!(p, [1, 2]);
    assert_eq!(r, ints(3, 4, &[0, 1, 0, -1, 0, 0, 1, 2, 0, 0, 0, 0]));
    let (x, k) = a.solve_affine(&b).unwrap();
    assert_eq!(x, ints(4, 2, &[0, 0, -3, 0, 2, 1, 0, 0]));
    assert_eq!(k, ints(4, 2, &[1, 0, 0, 1, 0, -2, 0, 1]));
    assert_eq!(a.mul(&x), b);
    assert_eq!(a.mul(&k), M::zeros(3, 2));
    assert_eq!(a.solve_columns(&b), None);
    let c = a.image_basis();
    assert_eq!(c.mul(&c.solve_columns(&b).unwrap()), b);
    for err in [M::identity(3), M::zeros(1, 2)] {
        assert!(a.solve_affine(&err).is_none());
        assert!(c.solve_columns(&err).is_none());
    }
}

#[test]
fn all_small_shapes_with_row_swaps_and_dependent_columns() {
    let mut state = 85u64;
    let mut next = || {
        state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
        state >> 32
    };
    for m in 0..=7 {
        for n in 0..=7 {
            for d in 0..=m.min(n) {
                let mut sample = |rows, cols| {
                    M::from_fn(rows, cols, |_, _| {
                        if next() % 4 == 0 {
                            return Q::ZERO;
                        }
                        Q::new(
                            Int::from((next() % 13) as i64 - 6),
                            Int::from(next() % 7 + 1),
                        )
                    })
                };
                let a = sample(m, d).mul(&sample(d, n));
                let y = sample(n, 2);
                let b = a.mul(&y);
                let (r, p) = a.rref();
                let rank = FieldMatrix::rank(&a);
                assert_eq!(rank, p.len());
                assert_eq!(rank, a.rank());
                assert_eq!(r.rref(), (r.clone(), p.clone()));
                let c = a.image_basis();
                assert_eq!(c.mul(&M::from_fn(rank, n, |i, j| r.get(i, j).clone())), a);
                let (columns, coordinates) = a.rank_factorization();
                assert_eq!(columns, c);
                assert_eq!((coordinates.rows(), coordinates.cols()), (rank, n));
                assert_eq!(columns.mul(&coordinates), a);
                let (rows, cols) = a.skeleton_indices();
                assert_eq!(cols, p);
                assert_eq!(rows.len(), rank);
                let u = M::from_fn(rank, rank, |i, j| a.get(rows[i], cols[j]).clone());
                let selected = M::from_fn(rank, n, |i, j| a.get(rows[i], j).clone());
                assert_eq!(u.solve_columns(&selected), Some(coordinates));
                let (x, k) = a.solve_affine(&b).unwrap();
                assert_eq!(a.mul(&x), b);
                assert_eq!(a.mul(&k), M::zeros(m, n - rank));
                assert_eq!(FieldMatrix::rank(&k), n - rank);
                assert_eq!(k, a.right_kernel_basis());
                assert_eq!(a.image_and_kernel(), (c, k));
                assert_eq!(a.solve_columns(&b), (rank == n).then_some(y));
                if m == n {
                    assert_eq!(a.inverse(), FieldMatrix::inverse(&a));
                    assert_eq!(
                        a.solve(&vec![Q::ONE; n]),
                        FieldMatrix::solve(&a, &vec![Q::ONE; n])
                    );
                }
            }
        }
    }
}

#[test]
fn large_pivot_minors() {
    let a = M::from_fn(7, 9, |i, j| {
        if j == 2 || j == 5 || (i + j) % 4 == 0 {
            return Q::ZERO;
        }
        Q::new(
            Int::from(3u64).pow(64 + (i * j + i + j) as u64),
            Int::from(53 + i * 13 + j),
        )
    });
    let b = M::identity(7);
    let (x, k) = a.solve_affine(&b).unwrap();
    assert_eq!(a.mul(&x), b);
    assert_eq!(a.mul(&k), M::zeros(7, 2));
    assert_eq!(
        a.image_basis().inverse(),
        FieldMatrix::inverse(&a.image_basis())
    );
}

#[test]
fn a_vanishing_minor_after_reduction_is_inconclusive() {
    let p = Int::from(65521);
    let mut a = M::identity(9);
    a.set(3, 3, Q::from_integer(p.clone()));
    a.set(2, 2, Q::new(Int::ONE, p.clone()));
    a.set(7, 8, Q::new(Int::from(-2), p.pow(10)));
    assert_eq!(a.rank(), 9);
    a.set(0, 0, Q::ZERO);
    assert_eq!(a.rank(), 8);
    let b = M::from_fn(8, 12, |i, j| Q::from(i64::from(i + 3 == j)));
    assert_eq!(b.rank(), 8);
    assert_eq!(b.transpose().rank(), 8);
}

#[test]
fn repeated_features_observations_and_zero_columns() {
    for m in [11, 17] {
        let mut a = M::from_fn(m, 11, |i, j| {
            let j = [3, 2, 5, 0, 2, 1, 5, 4, 6, 0, 4][j];
            if j == 6 {
                return Q::ZERO;
            }
            Q::new(Int::ONE, Int::from(1usize + i + j))
        });
        let check = |a: &M, expected| {
            assert_eq!(a.rank(), expected);
            assert_eq!(a.transpose().rank(), expected);
            assert_eq!(FieldMatrix::rank(a), expected);
        };
        check(&a, 6);
        // Duplicates modulo the test prime can be independent over Q.
        a.set(6, 4, a.get(6, 4).add(&Q::from(65521)));
        check(&a, 7);
        a.set(7, 8, Q::from(65521));
        check(&a, 8);
    }
}
