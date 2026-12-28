//! Implicit QL on real symmetric tridiagonal matrices. Both the eigensolver
//! and Gaussian quadrature need the rotations, but the latter only needs the
//! first row of the eigenvector matrix.

use crate::{Error, Float, Int, Result, RoundingMode::Nearest};

mod solve;
pub use solve::{TridiagonalLu, tridiagonal_lu};

// Test |e| <= 2^(8-w) sqrt(|ab|) using exponents alone. All values have
// the same precision. Rounding the left side up to a power of two and
// both factors on the right down makes this test conservative.
fn split(a: &Float, e: &Float, b: &Float, w: u64) -> bool {
    let Some(h) = e.exponent() else { return true };
    let (Some(x), Some(y)) = (a.exponent(), b.exponent()) else {
        return false;
    };
    2 * (i128::from(h) + 1 + i128::from(w) - 8) <= i128::from(x) + i128::from(y)
}

// The eigenvalue of the leading 2 by 2 block nearest a is a - e*t.
// This rationalized expression keeps |t| <= 1 without cancellation.
fn tangent(a: &Float, e: &Float, b: &Float, w: u64) -> Result<Float> {
    let mut delta = b.checked_sub(a, w, Nearest)?;
    delta.checked_ldexp_assign(-1)?;
    let mut radius = delta.checked_hypot(e, w, Nearest)?;
    if delta.is_sign_negative() {
        radius.neg_assign();
    }
    e.checked_div(&delta.checked_add(&radius, w, Nearest)?, w, Nearest)
}

// Chase the bulge from the high end of the active block toward the
// leading diagonal. The callback postmultiplies any requested rows of
// the eigenvector matrix by [[c,s],[-s,c]] in columns i and i+1.
pub(crate) fn diagonalize(
    d: &mut [Float],
    e: &mut [Float],
    max_steps: usize,
    mut rotate: impl FnMut(usize, &Float, &Float) -> Result<()>,
) -> Result<()> {
    debug_assert_eq!(e.len(), d.len().saturating_sub(1));
    let Some(first) = d.first() else {
        return Ok(());
    };
    let w = first.precision();
    let one = Float::from_int(&Int::ONE, w, Nearest);
    for l in 0..e.len() {
        let mut remaining = max_steps;
        'step: loop {
            let mut m = l;
            while m < e.len() && !split(&d[m], &e[m], &d[m + 1], w) {
                m += 1;
            }
            if m < e.len() {
                e[m] = Float::zero(w);
            }
            if m == l {
                break;
            }
            remaining = remaining.checked_sub(1).ok_or(Error::NoConvergence)?;
            let t = tangent(&d[l], &e[l], &d[l + 1], w)?;
            if m == l + 1 {
                // Finish a two-element block directly, including equal
                // diagonals and a zero or nearly zero eigenvalue.
                let c = one.checked_div(&one.checked_hypot(&t, w, Nearest)?, w, Nearest)?;
                let s = t.checked_mul(&c, w, Nearest)?;
                rotate(l, &c, &s)?;
                d[l] = t.neg().checked_fma(&e[l], &d[l], w, Nearest)?;
                d[m] = t.checked_fma(&e[l], &d[m], w, Nearest)?;
                e[l] = Float::zero(w);
                break;
            }

            // d[m] minus the Wilkinson shift, preserving the small
            // correction when the end diagonals are nearly equal.
            let mut g = t.checked_fma(&e[l], &d[m].checked_sub(&d[l], w, Nearest)?, w, Nearest)?;
            let (mut s, mut c) = (one.clone(), one.clone());
            let mut shift = Float::zero(w);
            for i in (l..m).rev() {
                let f = s.checked_mul(&e[i], w, Nearest)?;
                let b = c.checked_mul(&e[i], w, Nearest)?;
                let r = f.checked_hypot(&g, w, Nearest)?;
                if r.is_zero() {
                    // A new exact split. Complete the diagonal update
                    // on the right before restarting on the left.
                    d[i + 1] = d[i + 1].checked_sub(&shift, w, Nearest)?;
                    e[i + 1] = r;
                    continue 'step;
                }
                s = f.checked_div(&r, w, Nearest)?;
                c = g.checked_div(&r, w, Nearest)?;
                if i + 1 < m {
                    e[i + 1] = r;
                }
                let old = d[i + 1].checked_sub(&shift, w, Nearest)?;
                let mut twice = c.checked_mul(&b, w, Nearest)?;
                twice.checked_ldexp_assign(1)?;
                let h = d[i]
                    .checked_sub(&old, w, Nearest)?
                    .checked_fma(&s, &twice, w, Nearest)?;
                shift = s.checked_mul(&h, w, Nearest)?;
                d[i + 1] = old.checked_add(&shift, w, Nearest)?;
                g = c.checked_fma(&h, &b.neg(), w, Nearest)?;
                rotate(i, &c, &s)?;
            }
            d[l] = d[l].checked_sub(&shift, w, Nearest)?;
            e[l] = g;
        }
    }
    Ok(())
}
