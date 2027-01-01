//! Fast paths for the characteristic polynomial of an exact matrix.
use super::{Matrix, Ring};
use alloc::{vec, vec::Vec};

// Multiply the reversed polynomial by 1 − w T^k. Its constant
// coefficient stays one, and zero weights contribute no work.
fn factor<T: Ring>(v: &mut [T], degree: usize, k: usize, w: &T) {
    if !w.is_zero() {
        for i in (0..=degree).rev() {
            if !v[i].is_zero() {
                v[i + k] = v[i + k].clone() - v[i].clone() * w.clone();
            }
        }
    }
}

// Triangular matrices and matrices with at most one nonzero per row
// or per column need only O(n²) ring operations and O(n) workspace.
pub(super) fn structured<T: Ring>(a: &Matrix<T>) -> Option<Vec<T>> {
    let n = a.rows();
    let (mut lower, mut upper, mut rows, mut columns) = (true, true, true, true);
    let mut right = vec![n; n];
    let mut down = vec![n; n];
    for (i, row) in a.as_slice().chunks_exact(n).enumerate() {
        for (j, x) in row.iter().enumerate() {
            if x.is_zero() {
                continue;
            }
            lower &= j <= i;
            upper &= i <= j;
            rows &= right[i] == n;
            columns &= down[j] == n;
            if !lower && !upper && !rows && !columns {
                return None;
            }
            right[i] = j;
            down[j] = i;
        }
    }
    let mut out = vec![a.get(0, 0).zero(); n + 1];
    out[0] = a.get(0, 0).one();
    if lower || upper {
        for i in 0..n {
            factor(&mut out, i, 1, a.get(i, i));
        }
    } else {
        // A directed cycle contributes X^k − product(weights). Each
        // vertex outside the cycles contributes X. A walk closes a
        // new cycle only when it reaches its own earlier mark.
        let next = if rows { right } else { down };
        let mut mark = vec![n; n];
        let mut degree = 0;
        for start in 0..n {
            let mut i = start;
            while i != n && mark[i] == n {
                mark[i] = start;
                i = next[i];
            }
            if i == n || mark[i] != start {
                continue;
            }
            let mut k = 0;
            let mut w = out[0].clone();
            let mut r = i;
            loop {
                let c = next[r];
                let x = if rows { a.get(r, c) } else { a.get(c, r) };
                w = w * x.clone();
                k += 1;
                r = c;
                if r == i {
                    break;
                }
            }
            factor(&mut out, degree, k, &w);
            degree += k;
        }
    }
    out.reverse();
    Some(out)
}
