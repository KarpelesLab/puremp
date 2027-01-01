//! Exact Jordan chains under changes of rational basis.
#![cfg(all(feature = "matrix", feature = "rational"))]
use puremp::{Matrix, Rational as Q};
type M = Matrix<Q>;

fn block(a: &mut M, start: usize, size: usize, eigenvalue: &Q) {
    for i in start..start + size {
        a.set(i, i, eigenvalue.clone());
        if i > start {
            a.set(i - 1, i, Q::ONE);
        }
    }
}

fn verify(a: &M, x: &Q, expected: &[usize]) {
    let (b, lengths) = a.jordan_chains(x).unwrap();
    assert_eq!(lengths, expected);
    assert_eq!(a.jordan_block_lengths(x).unwrap(), expected);
    assert_eq!(b.cols(), expected.iter().sum());
    assert_eq!(b.rows(), a.rows());
    assert_eq!(b.rank(), b.cols());
    let mut j = M::zeros(b.cols(), b.cols());
    let mut offset = 0;
    for &k in expected {
        block(&mut j, offset, k, x);
        offset += k;
    }
    assert_eq!(a.mul(&b), b.mul(&j));
}

fn change(n: usize) -> M {
    let mut c = M::identity(n);
    for k in 0..3 * n {
        let i = (5 * k + 1) % n;
        let j = (i + 1 + k % (n - 1)) % n;
        let scale = Q::new((k as i64 % 7 - 3).into(), (k as i64 % 3 + 1).into());
        for t in 0..n {
            c.set(i, t, c.get(i, t).add(&scale.mul(c.get(j, t))));
        }
    }
    c
}

#[test]
fn chains_at_one_eigenvalue_including_a_nonsplit_complement() {
    let x: Q = "5/7".parse().unwrap();
    let mut j = M::zeros(18, 18);
    block(&mut j, 0, 3, &x);
    block(&mut j, 3, 5, &Q::ZERO);
    block(&mut j, 8, 1, &x);
    block(&mut j, 9, 3, &x);
    block(&mut j, 12, 2, &x);
    block(&mut j, 14, 2, &Q::ZERO);
    // The remaining characteristic factor is t²+1.
    j.set(16, 17, Q::MINUS_ONE);
    j.set(17, 16, Q::ONE);
    let c = change(18);
    let a = c.mul(&j).mul(&c.inverse().unwrap());
    for a in [j, a] {
        verify(&a, &x, &[1, 2, 3, 3]);
        verify(&a, &Q::ZERO, &[2, 5]);
        verify(&a, &Q::ONE, &[]);
    }
}

#[test]
fn all_small_partitions() {
    fn partitions(parts: &mut Vec<usize>, start: usize, left: usize, c: &M, inv: &M) {
        if left == 0 {
            let mut j = M::zeros(c.rows(), c.rows());
            let mut offset = 0;
            for &k in parts.iter() {
                block(&mut j, offset, k, &Q::MINUS_ONE);
                offset += k;
            }
            verify(&c.mul(&j).mul(inv), &Q::MINUS_ONE, parts);
            return;
        }
        for i in start..=left {
            parts.push(i);
            partitions(parts, i, left - i, c, inv);
            parts.pop();
        }
    }
    for n in 2..=9 {
        let c = change(n);
        partitions(&mut Vec::new(), 1, n, &c, &c.inverse().unwrap());
    }
    verify(&M::identity(0), &Q::ZERO, &[]);
    verify(&M::zeros(1, 1), &Q::ZERO, &[1]);
    let a = M::zeros(3, 4);
    assert!(a.jordan_chains(&Q::ONE).is_none());
    assert!(a.jordan_block_lengths(&Q::ONE).is_none());
}
