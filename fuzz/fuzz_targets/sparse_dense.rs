#![no_main]

use libfuzzer_sys::fuzz_target;
use puremp::{Int, Matrix, Poly, SparseMatrix, SparsePoly};

// A coordinate may occur repeatedly, including cancellation to zero.
// Accumulate a dense reference independently and compare both products.
fuzz_target!(|bytes: &[u8]| {
    let Some((&size, tail)) = bytes.split_first() else {
        return;
    };
    let m = 1 + usize::from(size & 7);
    let n = 1 + usize::from((size >> 3) & 7);
    let mut dense = Matrix::filled(Int::ZERO, m, n);
    let mut coeffs = vec![Int::ZERO; m * n];
    let mut entries = Vec::new();
    let mut terms = Vec::new();
    for pair in tail.as_chunks::<2>().0.iter().take(32) {
        let index = usize::from(pair[0]) % (m * n);
        let (i, j) = (index / n, index % n);
        let v = Int::from(i64::from(pair[1] as i8));
        dense.set(i, j, dense.get(i, j).add(&v));
        coeffs[index] = coeffs[index].add(&v);
        entries.push((i, j, v.clone()));
        terms.push((index, v));
    }
    let a = SparseMatrix::new(m, n, entries);
    let p = SparsePoly::new(terms);
    let f = Poly::new(coeffs);
    assert_eq!(a.to_dense(), dense);
    assert_eq!(
        a.mul(&a.transpose()).to_dense(),
        dense.mul(&dense.transpose())
    );
    assert_eq!(p.to_dense(), f);
    assert_eq!(p.mul(&p).to_dense(), f.mul(&f));
    assert_eq!(p.derivative().to_dense(), f.derivative());
});
