//! Certified elementary functions. Each attempt works with integers in
//! units of 2^-w. A computed center and an explicit absolute error bound
//! enclose the exact value, including argument reduction and series tails.
//! Only agreement of both endpoints in the requested mode permits a return.

use super::{
    Float, Repr, RoundingMode, atan_recip_scaled, shifted_magnitude, sign_of, split_atan_sum,
};
use crate::float_consts::{CONST_BITS, LN2_SIG, PI_SIG};
use crate::{Error, Int, Nat, Result};
use alloc::borrow::Cow;

#[derive(Clone, Copy, PartialEq, Eq)]
enum Function {
    Exp,
    Ln,
    Sin,
    Cos,
    Tan,
}

// Fractional bits available for extra work, including argument reduction.
const EXTRA_BITS: u64 = 4096;
// Bound indices and scratch-size arithmetic, including on 32-bit targets.
const MAX_BITS: u64 = (1 << 30) - 1;

macro_rules! checked_function {
    ($name:ident, $limited:ident, $kind:ident, $doc:literal) => {
        #[doc = $doc]
        ///
        /// Returns [`Error::Domain`] outside the finite real domain,
        /// [`Error::Overflow`] for an unrepresentable normalized exponent
        /// and [`Error::ResourceLimit`] if the rounding decision cannot be
        /// certified within `precision + 4096` working bits.
        pub fn $name(&self, precision: u64, mode: RoundingMode) -> Result<Float> {
            self.$limited(precision, mode, precision.max(1).saturating_add(EXTRA_BITS))
        }

        #[doc = $doc]
        ///
        /// `max_work_bits` limits fractional precision, including argument
        /// reduction, to at most `2^30 − 1` bits. It is not a memory limit.
        /// Intermediate integer products can be wider. If the requested
        /// precision exceeds the budget or the rounded endpoints still
        /// disagree at the limit, this returns [`Error::ResourceLimit`].
        /// Nonfinite inputs and domain errors yield [`Error::Domain`].
        /// Exponent overflow yields [`Error::Overflow`].
        pub fn $limited(
            &self,
            precision: u64,
            mode: RoundingMode,
            max_work_bits: u64,
        ) -> Result<Float> {
            evaluate(
                self,
                Function::$kind,
                precision.max(1),
                mode,
                max_work_bits.min(MAX_BITS),
            )
        }
    };
}

impl Float {
    checked_function!(
        checked_exp,
        checked_exp_with_limit,
        Exp,
        "Correctly rounded exponential of a finite input."
    );
    checked_function!(
        checked_ln,
        checked_ln_with_limit,
        Ln,
        "Correctly rounded natural logarithm of a strictly positive finite input."
    );
    checked_function!(
        checked_sin,
        checked_sin_with_limit,
        Sin,
        "Correctly rounded sine of a finite input in radians."
    );
    checked_function!(
        checked_cos,
        checked_cos_with_limit,
        Cos,
        "Correctly rounded cosine of a finite input in radians."
    );
    checked_function!(
        checked_tan,
        checked_tan_with_limit,
        Tan,
        "Correctly rounded tangent of a finite input in radians."
    );
}

fn top(x: &Float) -> i128 {
    i128::from(x.exponent().expect("finite nonzero")) + i128::from(x.precision()) - 1
}

// Beyond the table, compute 2^n times the constant with an explicit error.
// π/2 = 8 atan(1/5) − 2 atan(1/239). Each atan has error < 2 units
// (one truncated division and an alternating tail), hence error < 20.
// For ln(2) = 2 atanh(1/3), the positive tail after k terms is bounded
// by (3/4)·9^-k. Including truncation, the error is < 2 units.
fn compute_constant(half_pi: bool, n: u64) -> Int {
    if half_pi {
        let a = Int::from(atan_recip_scaled(5, n));
        let b = Int::from(atan_recip_scaled(239, n));
        a.mul_u64(8).sub(&b.mul_u64(2))
    } else {
        let (num, odd, power) = split_atan_sum(0, n / 3 + 2, 9, false);
        num.mul_u64(6)
            .mul_2k(n)
            .div_trunc(&Int::from(odd.mul(&power)))
    }
}

// The unit tests certify the full tables against the series to within
// one unit. Dropping low bits costs < 1 more unit. Outside the table,
// carry the larger error of the Machin formula explicitly so the series
// never needs to exceed the working precision budget.
fn constant_error(half_pi: bool, w: u64) -> u64 {
    if half_pi && w > CONST_BITS { 20 } else { 2 }
}

fn constant(half_pi: bool, w: u64) -> Int {
    if w > CONST_BITS {
        return compute_constant(half_pi, w);
    }
    let sig: &[u64] = if half_pi { &PI_SIG } else { &LN2_SIG };
    let shift = CONST_BITS - w + u64::from(half_pi);
    Int::from(Nat::from_limbs(&sig[(shift / 64) as usize..]).shr(shift % 64))
}

#[cfg(test)]
#[test]
fn certify_constant_tables() {
    // Bound the dyadic table error by one unit at its full precision.
    for (half_pi, sig) in [(false, &LN2_SIG[..]), (true, &PI_SIG[..])] {
        let reference = compute_constant(half_pi, CONST_BITS + 8);
        let table = Int::from(Nat::from_limbs(sig).shl(8 - u64::from(half_pi)));
        assert!(table.sub(&reference).abs().add_u64(20) <= Int::from(256));
    }
}

#[cfg(test)]
#[test]
fn certify_prime_log_tables() {
    use crate::float_mp::{PRIMES, SIGS};
    let w = crate::float_mp_consts::PLOG_BITS + 48;
    for (&prime, sig) in PRIMES[1..].iter().zip(SIGS) {
        let x = Float::from_int(&Int::from_u64(prime), 6, RoundingMode::Nearest);
        let (mid, radius) = logarithm(&x, w).unwrap();
        let table = Int::from(Nat::from_limbs(sig)).mul_2k(48);
        assert!(
            table.sub(&mid).abs().add(&radius) <= Int::ONE.mul_2k(48),
            "ln {prime}"
        );
    }
}

// Refine until a proof succeeds, spending the last attempt at the exact
// budget rather than skipping it when the guard doubles.
fn refine<T>(
    base: u64,
    limit: u64,
    mut attempt: impl FnMut(u64) -> Result<Option<T>>,
) -> Result<T> {
    if base > limit {
        return Err(Error::ResourceLimit);
    }
    let mut extra = 24;
    loop {
        let w = (base + extra).min(limit);
        if let Some(value) = attempt(w)? {
            return Ok(value);
        }
        if w == limit {
            return Err(Error::ResourceLimit);
        }
        extra *= 2;
    }
}

// A nonzero perturbation smaller than the spacing of the common grid for
// x and all rounding breakpoints can be represented by half a grid step.
// Include midpoints just below a power of two, where spacing is halved.
fn perturb(x: &Float, increase_magnitude: bool, p: u64, mode: RoundingMode) -> Result<Float> {
    let Repr::Normal { neg, sig, exp } = &x.repr else {
        unreachable!()
    };
    if x.precision() > p + 1 && sig.trailing_zeros() < x.precision() - p - 1 {
        // The input is neither exact nor a tie at the target precision.
        // Its rounding is unchanged. Avoid copying a huge significand.
        return Float::round_sig(*neg, Cow::Borrowed(sig), i128::from(*exp), p, mode)
            .map(|(value, _)| value);
    }
    let shift = i128::from(p + 3) - i128::from(x.precision());
    let mut m = shifted_magnitude(sig, shift)?;
    if increase_magnitude {
        m.add_assign_u64(1);
    } else {
        m.sub_assign_u64_unchecked(1);
    }
    Float::round_sig(*neg, Cow::Owned(m), i128::from(*exp) - shift, p, mode).map(|(value, _)| value)
}

fn evaluate(x: &Float, op: Function, p: u64, mode: RoundingMode, limit: u64) -> Result<Float> {
    if !x.is_finite() || (op == Function::Ln && (x.is_zero() || x.is_sign_negative())) {
        return Err(Error::Domain);
    }
    if p > limit {
        return Err(Error::ResourceLimit);
    }
    if x.is_zero() {
        return Ok(match op {
            Function::Exp | Function::Cos => Float::from_int(&Int::ONE, p, mode),
            _ => Float::zero_signed(x.is_sign_negative(), p),
        });
    }
    let e = top(x);
    if op == Function::Ln {
        if e == 0 && x.significand().unwrap().trailing_zeros() == x.precision() - 1 {
            return Ok(Float::zero(p));
        }
        if (-1..=0).contains(&e) && x.precision() > p + 2 {
            // ln(1+d) lies strictly between d-d² and d for 0 < |d| < 1/2.
            // Subtract one *before* rounding to avoid losing the entire
            // result for inputs such as 1 + 2^-100000.
            let one = Float::from_int(&Int::ONE, 1, mode);
            let (d, exact) = x.sub_ternary(&one, (p + 1).min(limit), RoundingMode::Nearest);
            if exact == core::cmp::Ordering::Equal && !d.is_zero() && top(&d) < -i128::from(p) - 4 {
                return perturb(&d, d.is_sign_negative(), p, mode);
            }
        }
        // AGM evaluates an integral of size O(w) before subtracting the
        // normalization term. Cover that scale on the first attempt.
        let scale_bits = if p >= 1536 { u64::from(p.ilog2()) } else { 0 };
        return refine((p + scale_bits).min(limit), limit, |w| {
            let (mid, radius) = logarithm(x, w)?;
            agree(mid, radius, -i128::from(w), p, mode)
        });
    }
    if op == Function::Exp && e >= 63 {
        return Err(Error::Overflow);
    }

    // Avoid any work proportional to a huge *negative* exponent. For
    // |x| < 1/2, |sin(x)-x| and |tan(x)-x| are below |x|^3, while
    // |exp(x)-1| < 2|x| and 0 < 1-cos(x) < |x|^2.
    if e < -1 {
        let bits = x.precision() - x.significand().unwrap().trailing_zeros();
        let grid = e - i128::from(bits.max(p + 2)) + 1;
        match op {
            Function::Sin | Function::Tan if 3 * (e + 1) <= grid => {
                return perturb(x, op == Function::Tan, p, mode);
            }
            Function::Exp | Function::Cos
                if (if op == Function::Exp {
                    e + 2
                } else {
                    2 * (e + 1)
                }) < -i128::from(p) =>
            {
                let one = Float::from_int(&Int::ONE, 1, mode);
                return perturb(&one, op == Function::Exp && !x.is_sign_negative(), p, mode);
            }
            _ => {}
        }
    }

    let extra = reduction_bits(e, limit)?;
    // Divide the argument by 2^j to shorten the series, then undo it
    // with squaring/double-angle formulas. Each stage costs two guard
    // bits. Keep small evaluations and multi-prime exp unscaled.
    let exponential = op == Function::Exp;
    let j = if p < 512 || (exponential && p <= 8192) {
        0
    } else {
        // Rectangular splitting costs O(√(p/j)) full multiplies,
        // balanced by j doublings when j is about the cube root of p.
        let split = if p >= 2048 {
            1u64 << ((p.ilog2() + 1) / 3)
        } else {
            p.isqrt() / 2
        };
        split.min(limit.saturating_sub(p + extra + 24) / 2)
    };
    refine(p + extra + 2 * j, limit, |w| {
        let Some((q, r, reduction_error)) = reduce(x, w, op != Function::Exp)? else {
            return Ok(None);
        };
        // After reduction, discard the extra bits needed only to absorb
        // multiplication of the constant's uncertainty by the quadrant.
        let local = w - extra;
        let r = r.div_2k_trunc(extra + j);
        let error = reduction_error.div_2k_trunc(extra + j).add_u64(2);
        if exponential
            && j == 0
            && p >= 384
            && local <= crate::float_mp_consts::PLOG_BITS
            && let Some(mp) = crate::float_mp::reduce(&r, &constant(false, local), local)
        {
            let k = q.to_i128().ok_or(Error::Overflow)? + i128::from(mp.power);
            let error = error.add_u64(mp.error);
            if mp.residual.abs().add(&error) > Int::ONE.mul_2k(local) {
                return Ok(None);
            }
            let (sum, _, truncation) = series(&mp.residual, local, true);
            let radius = error.mul_u64(3).add_u64(truncation);
            // Preserve at least local bits of the exact smooth factor,
            // whatever the relative sizes of its numerator and denominator.
            let shift = i128::from(mp.denominator.bit_len()) - i128::from(mp.numerator.bit_len());
            let num = mp.numerator.mul_2k(shift.max(0) as u64);
            let den = mp.denominator.mul_2k((-shift).max(0) as u64);
            let lo = sum.sub(&radius).mul(&num).div_floor(&den);
            let hi = sum.add(&radius).mul(&num).div_floor(&den).add_u64(1);
            return agree_bounds(lo, hi, k - i128::from(local) - shift, p, mode);
        }
        let (mut even, mut odd, truncation) = series(&r, local, exponential);
        if exponential {
            // exp' < 3 on [-1,1]. The final multiplication by 2^q is exact.
            let radius = error.mul_u64(3).add_u64(truncation + 1).mul_2k(2 * j);
            if j != 0 {
                // Before each squaring the true value lies in [0,2].
                // Clamp to this interval so |a²-b²| ≤ 4|a-b|. Each
                // truncation adds < 1, absorbed by one initial unit.
                let bound = Int::ONE.mul_2k(local + 1);
                for _ in 0..j {
                    if even > bound {
                        even = bound.clone();
                    }
                    even = even.square().div_2k_trunc(local);
                }
            }
            let k = q.to_i128().ok_or(Error::Overflow)?;
            return agree(even, radius, k - i128::from(local), p, mode);
        }
        // Sine and cosine have derivative bounded by one.
        let radius = error.add_u64(truncation + 1).mul_2k(2 * j);
        if j != 0 {
            // On [-1,1]² the maps 2sc and 1−2s² are 4-Lipschitz
            // in the max norm. Clamping cannot increase the error.
            let unit = Int::ONE.mul_2k(local);
            let neg = unit.neg();
            for _ in 0..j {
                let s = (&odd).clamp(&neg, &unit);
                let c = (&even).clamp(&neg, &unit);
                let twice = s.mul(c).div_2k_trunc(local - 1);
                even = unit.sub(&s.square().div_2k_trunc(local - 1));
                odd = twice;
            }
        }
        let (s, c) = match q.mod_2k(2).to_u64().unwrap() {
            0 => (odd, even),
            1 => (even, odd.neg()),
            2 => (odd.neg(), even.neg()),
            _ => (even.neg(), odd),
        };
        if op == Function::Tan {
            return tangent(s, c, radius, p, mode);
        }
        agree(
            if op == Function::Sin { s } else { c },
            radius,
            -i128::from(local),
            p,
            mode,
        )
    })
}

fn reduction_bits(e: i128, limit: u64) -> Result<u64> {
    if e > i128::from(limit) {
        return Err(Error::ResourceLimit);
    }
    Ok(e.max(0) as u64)
}

// x = q·C + r, with C either π/2 or ln(2). Any integer q works provided
// the *true* residual lies in [-1,1]. Each unit lost in C costs |q| units
// in the residual. Truncating the original input costs less than one unit.
fn reduce(x: &Float, w: u64, half_pi: bool) -> Result<Option<(Int, Int, Int)>> {
    let shift = i128::from(x.exponent().unwrap()) + i128::from(w);
    let a = Int::from(shifted_magnitude(x.significand().unwrap(), shift)?);
    let (q, r) = if top(x) < -2 {
        (Int::ZERO, a)
    } else {
        let c = constant(half_pi, w);
        let q = a.add(&c.div_2k_trunc(1)).div_trunc(&c);
        let r = a.sub(&q.mul(&c));
        (q, r)
    };
    let error = q.mul_u64(constant_error(half_pi, w)).add_u64(1);
    if r.abs().add(&error) > Int::ONE.mul_2k(w) {
        return Ok(None);
    }
    Ok(Some(if x.is_sign_negative() {
        (q.neg(), r.neg(), error)
    } else {
        (q, r, error)
    }))
}

// For u = |r|/S ≤ 1, t_k approximates S·u^k/k!, S = 2^w. The first
// term is exact. Truncating floor(floor(t*u)/k) loses < 1 unit, so
// the error after k ≥ 2 is < 1 + 2/k ≤ 2 units. At the first zero,
// the remaining exact tail is < 4 units by a geometric bound (ratio ≤ 1/2).
// For exp the first output is the whole sum. Otherwise the outputs are
// cos and sin, sharing every multiply and small division.
fn series(r: &Int, w: u64, exponential: bool) -> (Int, Int, u64) {
    let mag = r.magnitude_ref();
    if w >= 2048 && mag.bit_len() < w {
        return rectangular(r, &mag, w, exponential);
    }
    let mut even = Nat::one().shl(w);
    let mut odd = Nat::zero();
    let mut term = mag.as_ref().clone();
    for k in 1u64.. {
        if term.is_zero() {
            let odd = Int::from_sign_magnitude(sign_of(r.is_negative()), odd);
            return (Int::from(even), odd, 2 * k + 4);
        }
        let (sum, subtract) = if exponential {
            (&mut even, r.is_negative() && k % 2 == 1)
        } else {
            (if k % 2 == 0 { &mut even } else { &mut odd }, k & 2 != 0)
        };
        if subtract {
            sum.sub_assign_limbs(term.as_limbs());
        } else {
            sum.add_assign_limbs(term.as_limbs());
        }
        term = term.mul(&mag).shr(w).divmod_small(k + 1).0;
    }
    unreachable!()
}

// Evaluate on z ≤ 1/2 in blocks of c terms. All denominator factors
// are ≥ 1. Each truncated power of z has error < 2 scaled units by
// induction (1 + 2/2). The error of the block-leading term stays < 4:
// the previous error is multiplied by z^c ≤ 1/4, the approximate
// multiplier costs < 2, and the truncation < 1. The block polynomial
// has magnitude ≤ 2 by geometric summation, error < 2c units, so each
// block contributes < 2·4 + 2c + 1 units including final truncation.
// Once the block leader truncates to zero the remaining tail costs < 8.
//
// The first block starting beyond w / gap must be zero, since the
// computed leaders are lower bounds and z ≤ 2^-gap. Choosing c² ≥
// this term count also keeps the internal iteration cap nonbinding.
fn rectangular(r: &Int, mag: &Nat, w: u64, exponential: bool) -> (Int, Int, u64) {
    use super::{power_series_rect, rect_block_width, scaled_powers};
    let z = if exponential {
        mag.clone()
    } else {
        mag.square().shr(w)
    };
    let gap = w - z.bit_len();
    let terms = w / gap + 1;
    let c = rect_block_width(terms);
    let powers = scaled_powers(&z, w, c);
    let blocks = terms.div_ceil(c as u64);
    let error = blocks * (2 * c as u64 + 9) + 8;
    let sum = |alternating, q: fn(u64) -> u64| {
        power_series_rect(w, c, &powers, alternating, false, |_| 1, q)
    };
    if exponential {
        return (Int::from(sum(r.is_negative(), |k| k)), Int::ZERO, error);
    }
    // Rounding z = (r/S)² down costs ≤ 4 units per series:
    // Σ k·z^(k−1) ≤ 4. One additional truncation produces sin.
    let even = sum(true, |k| (2 * k - 1) * (2 * k));
    let odd = sum(true, |k| (2 * k) * (2 * k + 1)).mul(mag).shr(w);
    (
        Int::from(even),
        Int::from_sign_magnitude(sign_of(r.is_negative()), odd),
        error + 5,
    )
}

// x = 2^e·m, 1 ≤ m < 2. Replacing m by its truncation costs < 1 unit
// in ln(m). Then y = (m-1)/(m+1) ≤ 1/3, so rounding down y costs < 3
// units in 2·atanh(y). Truncating y² and each subsequent multiplication
// keeps the error of the odd powers below 2 units (1 + 1/3 + 2/9 < 2).
// Each divided term costs < 3 units and the tail after a zero power
// costs < 2/(1-1/9) units, before doubling.
fn logarithm(x: &Float, w: u64) -> Result<(Int, Int)> {
    let unit = Nat::one().shl(w);
    let m = shifted_magnitude(
        x.significand().unwrap(),
        i128::from(w + 1) - i128::from(x.precision()),
    )?;
    if w >= 1536 {
        return log_agm(m, top(x), w);
    }
    let (mut power, _) = m
        .checked_sub(&unit)
        .unwrap()
        .shl(w)
        .div_rem(&m.add(&unit))
        .unwrap();
    let z = power.square().shr(w);
    let mut sum = Nat::zero();
    let mut k = 0;
    while !power.is_zero() {
        let term = power.divmod_small(2 * k + 1).0;
        sum.add_assign_limbs(term.as_limbs());
        power = power.mul(&z).shr(w);
        k += 1;
    }
    let e = Int::from_i128(top(x));
    let mut mid = Int::from(sum.shl(1));
    if !e.is_zero() {
        mid.addmul(&e, &constant(false, w));
    }
    Ok((mid, e.abs().mul_u64(2).add_u64(6 * k + 10)))
}

// Let I(a,b) = ∫₀^∞ dt / √((t²+a²)(t²+b²)). The substitution
// u = (t−ab/t)/2, then symmetry about zero, gives AGM invariance.
// Consequently π/(2a_n) ≤ I(1,b) ≤ π/(2b_n) at every step.
//
// Take b=1/m ≤ 2^-w. By t → b/t, I(1,b) is twice the integral
// from √b to infinity. Replacing √(t²+b²) there by t increases I by
// at most b²∫_{√b}^∞ t^-3 dt = b/2, using (1+z)^(-1/2) ≥ 1−z/2.
// The resulting 2 asinh(1/√b) exceeds ln(4/b) by 2 ln((1+√(1+b))/2)
// in [0,b/2]. Thus |I−ln(4/b)| ≤ b/2, less than one unit.
fn log_agm(m: Nat, e: i128, w: u64) -> Result<(Int, Int)> {
    use RoundingMode::TowardNegative as down;
    let mut a = Float::from_int(&Int::ONE, w, down);
    let mut b = a.div(&Float::from_int(&Int::from(m), w + 1, down), w, down);
    let mut n = 0;
    // Both means are monotone and homogeneous. With u=2^(1−w),
    // each computed component therefore lies between (1−u)^(2n+1)
    // times its ideal value and that value (≤2 roundings per step).
    let mean = loop {
        let next = a.add(&b, w, down).scale_pow2(-1);
        b = a.mul(&b, w, down).sqrt(w, down);
        a = next;
        n += 1;
        let diff = a.sub(&b, w, down);
        if diff.is_zero() || top(&diff) < top(&a) - i128::from(w.div_ceil(2)) - 1 {
            // |a−b| ≤ 2^(-w/2)·a, including rounding of the difference.
            // For A=(a+b)/2, G=√(ab), A−G=(a−b)²/(4(A+G)) ≤ 2^-w A.
            // One arithmetic mean gives full precision without another
            // product and square root. Write D for its rounded-down value.
            break a.add(&b, w, down).scale_pow2(-1);
        }
        if n >= 2 * u64::from(w.ilog2()) + 8 {
            return Err(Error::ResourceLimit);
        }
    };
    // The ideal AGM lies between (1−2^-w)D and D/(1−u)^(2n+2).
    // For P approximating π/2, |P−π/2| ≤ 20·2^-w and P ≥ 1.
    // Thus I relative to P/D is at least 1−(4n+4+20)·2^-w
    // by Bernoulli, and at most 1+42·2^-w by the geometric bound.
    // Use one integer division and charge its truncation to the radius.
    let q = constant(true, w)
        .mul_2k(mean.exponent().unwrap().unsigned_abs())
        .div_trunc(&Int::from(mean.significand().unwrap().clone()));
    let factor = Int::from_i128(e - i128::from(w) - 2);
    let radius = q
        .add_u64(1)
        .mul_u64(4 * n + 42)
        .div_2k_trunc(w)
        .add(&factor.abs().mul_u64(2))
        .add_u64(4); // division, radius truncation, integral and input errors
    Ok((q.add(&factor.mul(&constant(false, w))), radius))
}

fn agree(mid: Int, radius: Int, exp: i128, p: u64, mode: RoundingMode) -> Result<Option<Float>> {
    agree_bounds(mid.sub(&radius), mid.add(&radius), exp, p, mode)
}

fn agree_bounds(lo: Int, hi: Int, exp: i128, p: u64, mode: RoundingMode) -> Result<Option<Float>> {
    let round = |n: Int| {
        Float::round_sig(
            n.is_negative(),
            Cow::Owned(n.into_magnitude()),
            exp,
            p,
            mode,
        )
        .map(|(value, _)| value)
    };
    match (round(lo), round(hi)) {
        (Ok(lo), Ok(hi)) if lo == hi => Ok(Some(lo)),
        (Err(e), Err(_)) => Err(e),
        _ => Ok(None),
    }
}

// Once both signs are certain, the extreme absolute tangents are the
// ratios of opposite endpoints. Never divide through an uncertain pole.
fn tangent(s: Int, c: Int, radius: Int, p: u64, mode: RoundingMode) -> Result<Option<Float>> {
    let neg = s.is_negative() != c.is_negative();
    let (a, b) = (s.abs(), c.abs());
    if a <= radius || b <= radius {
        return Ok(None);
    }
    let exact = |n: Int| Float::from_int(&n, u64::from(n.bit_len()), RoundingMode::Nearest);
    let numerator = |m: Int| exact(if neg { m.neg() } else { m });
    let first = numerator(a.sub(&radius)).checked_div(&exact(b.add(&radius)), p, mode)?;
    let last = numerator(a.add(&radius)).checked_div(&exact(b.sub(&radius)), p, mode)?;
    Ok((first == last).then_some(first))
}

#[cfg(feature = "interval")]
impl Float {
    // floor(2x/π). The residual sign tells which side of the multiple we
    // are on because |r| ≤ 1 < π/2. Only x = 0 can be an exact boundary.
    pub(crate) fn quarter_turn(&self, limit: u64) -> Result<Int> {
        if self.is_zero() || top(self) < 0 {
            return Ok(if self.sign() == crate::Sign::Negative {
                Int::MINUS_ONE
            } else {
                Int::ZERO
            });
        }
        let limit = limit.min(MAX_BITS);
        let extra = reduction_bits(top(self), limit)?;
        refine(1 + extra, limit, |w| {
            let Some((q, r, error)) = reduce(self, w, true)? else {
                return Ok(None);
            };
            if r.abs() <= error {
                return Ok(None);
            }
            Ok(Some(if r.is_negative() { q.sub_u64(1) } else { q }))
        })
    }
}
