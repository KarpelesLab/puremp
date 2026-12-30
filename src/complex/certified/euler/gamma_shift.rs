//! Evaluate the logarithm of a rising factorial with a continuous
//! phase. A balanced product uses one logarithm and one atan2 for
//! the whole shift and controls wrapping of interval products.
use super::{B, C, Error, Float, Nearest, Pair, Result, RoundingMode, mul};
use RoundingMode::{TowardNegative as Down, TowardPositive as Up};

// The accumulated phase is arg(value) + quarters·π/2, with Re(value)>0.
struct Product {
    value: Pair,
    quarters: i64,
}

fn shifted(x: &Float, j: u64, w: u64) -> Result<Float> {
    let (t, exact) = x.add_ternary(&B::integer(j, w).lo, w, Nearest);
    if exact.is_eq() {
        Ok(t)
    } else {
        Err(Error::ResourceLimit)
    }
}

fn product(z: &C, start: u64, count: u64, w: u64) -> Result<Product> {
    if count == 1 {
        let x = shifted(&z.re, start, w)?;
        let side = if z.im.is_sign_negative() { -1 } else { 1 };
        let (value, quarters) = if x.is_zero() {
            if z.im.is_zero() {
                return Err(Error::Domain);
            }
            ((B::point(&z.im.abs()), B::integer(0, w)), side)
        } else if x.is_sign_negative() {
            ((B::point(&x.neg()), B::point(&z.im.neg())), 2 * side)
        } else {
            ((B::point(&x), B::point(&z.im)), 0)
        };
        return Ok(Product { value, quarters });
    }
    let k = count / 2;
    let a = product(z, start, k, w)?;
    let b = product(z, start + k, count - k, w)?;
    let (x, y) = mul(&a.value, &b.value)?;
    // Both child phases are strictly between −π/2 and π/2 after
    // removing their quarter turns. Hence their sum lies strictly in
    // (−π,π), and the sign of the imaginary part selects the rotation.
    let zero = Float::zero(1);
    let (value, turn) = if x.lo >= y.magnitude() && x.lo > zero {
        ((x, y), 0)
    } else if y.lo > zero {
        ((y, x.neg()), 1)
    } else if y.hi < zero {
        ((y.neg(), x), -1)
    } else {
        return Err(Error::ResourceLimit);
    };
    Ok(Product {
        value,
        quarters: a.quarters + b.quarters + turn,
    })
}

// Return the shifted argument and the sum of principal logarithms of
// z+j. The phase count also distinguishes the two lips of the cut.
pub(super) fn shift(z: &C, n: u64, w: u64) -> Result<(C, Pair)> {
    let mut arg = C::new(z.re.round(w, Nearest), z.im.round(w, Nearest));
    if arg.re >= B::integer(n, w).lo {
        return Ok((arg, (B::integer(0, w), B::integer(0, w))));
    }
    let count = (n as i64 - arg.re.floor().unwrap().to_i64().unwrap()) as u64;
    let Product {
        value: (x, y),
        quarters,
    } = product(&arg, 0, count, w)?;
    arg.re = shifted(&arg.re, count, w)?;

    // On the right half-plane atan2 is increasing in y. Its
    // derivative in x has the opposite sign from y.
    let mut phase = B {
        lo: y.lo.checked_atan2(
            if y.lo.is_sign_negative() {
                &x.lo
            } else {
                &x.hi
            },
            w,
            Down,
        )?,
        hi: y.hi.checked_atan2(
            if y.hi.is_sign_negative() {
                &x.hi
            } else {
                &x.lo
            },
            w,
            Up,
        )?,
    };
    if quarters != 0 {
        let half_pi = B::at(|r| Float::checked_pi(w, r)?.checked_ldexp(-1))?;
        let turns = half_pi.mul(&B::integer(quarters.unsigned_abs(), w))?;
        phase = if quarters < 0 {
            phase.sub(&turns)
        } else {
            phase.add(&turns)
        };
    }
    let norm = x.mul(&x)?.add(&y.mul(&y)?);
    // If the imaginary interval straddles zero, retain x² as
    // a positive lower bound for the squared modulus.
    let lower = if y.lo.is_sign_negative() != y.hi.is_sign_negative() {
        x.lo.checked_mul(&x.lo, w, Down)?
    } else {
        norm.lo
    };
    let real = B {
        lo: lower.checked_ln(w, Down)?.checked_ldexp(-1)?,
        hi: norm.hi.checked_ln(w, Up)?.checked_ldexp(-1)?,
    };
    Ok((arg, (real, phase)))
}
