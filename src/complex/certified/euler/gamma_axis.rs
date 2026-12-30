//! Small displacements from integer arguments of Γ and log Γ.
use super::{B, C, Error, Float, Nearest, Pair, Result, RoundingMode};
use crate::Int;
use RoundingMode::{TowardNegative as Down, TowardPositive as Up};

// If |x| is strictly below an exact bound, exclude both endpoints.
// A point one step inside at w+1 bits has the same rounding as every
// value between that point and the excluded limit, for output precision
// below w. This replacement is valid only at final rounding.
pub(crate) fn strict_final(x: &mut B, bound: &B) {
    if bound.lo == bound.hi {
        let inside = || {
            bound
                .lo
                .round(bound.lo.precision() + 1, Nearest)
                .next_down()
        };
        if x.hi >= bound.lo {
            x.hi = inside();
        }
        if x.lo <= bound.lo.neg() {
            x.lo = inside().neg();
        }
    }
}

// Euler's integral gives |Γ(n+it)| < (n−1)! for n > 0 and t ≠ 0.
// Recurrence also gives |Γ(−k+it)| < 1/(k! |t|) for k ≥ 0.
pub(super) fn integer_limit(z: &C, value: &mut Pair, w: u64) -> Result<()> {
    if z.im.abs() > Float::from_f64(0.03125, 1, Nearest) {
        return Ok(());
    }
    let n = z.re.trunc().unwrap().to_i64().unwrap();
    if z.re != Float::from_int(&Int::from(n), w, Nearest) {
        return Ok(());
    }
    // Only bounds representable at working precision need special
    // handling. Larger factorials have too many odd factors.
    if (1..=2 * w as i64 + 1).contains(&n) {
        let (f, exact) = Float::from_int_ternary(&Int::factorial(n as u64 - 1), w, Nearest);
        if exact.is_eq() {
            strict_final(&mut value.0, &B::point(&f));
        }
    } else if (-2..=0).contains(&n) {
        let denominator = z.im.abs().checked_ldexp(i64::from(n == -2))?;
        let bound = B::integer(1, w).div(&B::point(&denominator))?;
        strict_final(&mut value.1, &bound);
    }
    Ok(())
}

// Reflection gives 2 Re log Γ(1+it) = −log(sinh(πt)/(πt)).
// Enclose sinh(πt)/(πt)−1 directly so the quadratic term survives.
// At 2+it, recurrence adds log(1+t²) to the doubled real part.
pub(super) fn near_unit(z: &C, real: &mut B, w: u64) -> Result<()> {
    let two = B::integer(2, w);
    if z.im.is_zero()
        || z.im.abs() > Float::from_f64(0.03125, 1, Nearest)
        || (z.re != Float::from_f64(1., 1, Nearest) && z.re != two.lo)
    {
        return Ok(());
    }
    let t = B::point(&z.im.round(w, Nearest));
    let a = B::at(|m| Float::checked_pi(w, m))?.mul(&t)?;
    let x = a.mul(&a)?;
    let threshold = x.hi.checked_ldexp(-(w as i64))?;
    let log1p = |v: &B| -> Result<B> {
        Ok(B {
            lo: v.lo.checked_log1p(w, Down)?,
            hi: v.hi.checked_log1p(w, Up)?,
        })
    };
    let mut term = B::integer(1, w);
    let mut sum = B::integer(0, w);
    for k in 1..=w + 8 {
        term = term.mul(&x)?.div(&B::integer(2 * k * (2 * k + 1), w))?;
        if term.hi <= threshold {
            // Every remaining ratio is below 1/2.
            sum.hi = sum.hi.add(&term.hi.checked_ldexp(1)?, w, Up);
            let mut log = log1p(&sum)?.neg();
            if z.re == two.lo {
                log = log.add(&log1p(&t.mul(&t)?)?);
            }
            *real = log.div(&two)?;
            return Ok(());
        }
        sum = sum.add(&term);
    }
    Err(Error::ResourceLimit)
}
