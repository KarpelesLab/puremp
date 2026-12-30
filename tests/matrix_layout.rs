//! Dense matrix layout, storage reuse and cloning bounds.
#![cfg(feature = "matrix")]

use puremp::Matrix;
use std::cell::Cell;

#[test]
fn nonclone_elements_and_rectangular_cycles() {
    #[derive(Debug, PartialEq)]
    struct Entry(usize, usize);
    for m in 0..40 {
        for n in 0..40 {
            let mut next = 0;
            let a = Matrix::from_fn(m, n, |i, j| {
                assert_eq!(i * n + j, next);
                next += 1;
                Entry(i, j)
            });
            assert_eq!(next, m * n);
            let buf = a.as_slice().as_ptr();
            let mut b = a.into_transpose();
            assert_eq!((b.rows(), b.cols()), (n, m));
            assert_eq!(b, Matrix::from_fn(n, m, |i, j| Entry(j, i)));
            assert_eq!(b.as_slice().as_ptr(), buf);
            b.transpose_in_place();
            assert_eq!(b, Matrix::from_fn(m, n, Entry));
            let entries = b.into_vec();
            assert_eq!(entries.as_ptr(), buf);
        }
    }
}

#[test]
fn borrowed_transpose_clones_once_per_entry() {
    struct Count<'a>(usize, &'a Cell<usize>);
    impl Clone for Count<'_> {
        fn clone(&self) -> Self {
            self.1.set(self.1.get() + 1);
            Self(self.0, self.1)
        }
    }
    for (m, n) in [
        (1, 8),
        (8, 1),
        (12, 12),
        (2, 17),
        (19, 10),
        (64, 64),
        (65, 65),
        (127, 127),
        (256, 256),
    ] {
        let count = Cell::new(0);
        let a = Matrix::from_fn(m, n, |i, j| Count(i * n + j, &count));
        let b = a.transpose();
        assert_eq!(count.get(), m * n);
        for i in 0..m {
            for j in 0..n {
                assert_eq!(b.get(j, i).0, i * n + j);
            }
        }
    }
}

#[test]
fn empty_and_zero_sized_elements() {
    for (m, n) in [(usize::MAX, 0), (0, usize::MAX)] {
        let a = Matrix::<u8>::from_fn(m, n, |_, _| panic!());
        assert_eq!(a.transpose(), Matrix::new(n, m, vec![]));
        assert_eq!(a.into_transpose(), Matrix::new(n, m, vec![]));
    }
    let mut a = Matrix::new(2, 13, vec![(); 26]);
    a.transpose_in_place();
    assert_eq!((a.rows(), a.cols()), (13, 2));
    assert!(std::panic::catch_unwind(|| Matrix::from_fn(usize::MAX, 2, |_, _| ())).is_err());
}
