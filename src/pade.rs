//! Polynomial Euclidean division shared by Taylor series and rational local factors.
use crate::{Error, Field, Result, Ring};
use alloc::{vec, vec::Vec};
use core::mem;

fn trim<T: Ring>(v: &mut Vec<T>) {
    while v.last().is_some_and(Ring::is_zero) {
        v.pop();
    }
}

fn subtract_scaled<T: Ring>(dst: &mut [T], src: &[T], scale: &T) {
    for (x, y) in dst.iter_mut().zip(src) {
        if !y.is_zero() {
            *x = x.clone() - y.clone() * scale.clone();
        }
    }
}

/// Normalized [m/n] approximant for a nonempty slice of m+n+1 finite coefficients.
pub(crate) fn polynomials<T: Field>(data: &[T], m: usize) -> Result<(Vec<T>, Vec<T>)> {
    let count = data.len();
    debug_assert!(m < count);
    let zero = data[0].zero();
    let one = data[0].one();
    let mut p = data.to_vec();
    trim(&mut p);
    let mut q = vec![one.clone()];
    if p.len() > m + 1 {
        // Each remainder is A*t^count + Q*f. Track only Q. On the
        // first remainder of degree <= m, deg Q is count minus the
        // preceding remainder's degree, hence at most n.
        let mut prev = vec![zero.clone(); count + 1];
        prev[count] = one.clone();
        let mut prev_q = Vec::new();
        while p.len() > m + 1 {
            let leading = p.last().unwrap().inv().ok_or(Error::Domain)?;
            while prev.len() >= p.len() {
                let shift = prev.len() - p.len();
                // Remove the cancelled leading term explicitly so
                // rounding cannot keep the degree from decreasing.
                let scale = prev.pop().unwrap() * leading.clone();
                subtract_scaled(&mut prev[shift..], &p[..p.len() - 1], &scale);
                trim(&mut prev);
                if prev_q.len() < shift + q.len() {
                    prev_q.resize(shift + q.len(), zero.clone());
                }
                subtract_scaled(&mut prev_q[shift..], &q, &scale);
            }
            mem::swap(&mut prev, &mut p);
            mem::swap(&mut prev_q, &mut q);
        }
        // A and Q are coprime by the Euclidean invariant. If Q(0)
        // vanishes, dividing out t would lose the required contact
        // order because A(0) is nonzero.
        let inv = q[0].inv().ok_or(Error::Domain)?;
        q[0] = one;
        for c in p.iter_mut().chain(&mut q[1..]) {
            *c = c.clone() * inv.clone();
        }
        trim(&mut q);
    }
    if p.is_empty() {
        p.push(zero);
    }
    Ok((p, q))
}
