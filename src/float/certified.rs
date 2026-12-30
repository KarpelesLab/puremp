//! Certified elementary functions. Each attempt works with integers in
//! units of 2^-w. A computed center and an explicit absolute error bound
//! enclose the exact value, including argument reduction and series tails.
//! Only agreement of both endpoints in the requested mode permits a return.

use super::{
    Float, Repr, RoundingMode, atan_recip_scaled, atan_series, shifted_magnitude, sign_of,
};
use crate::float_consts::{CONST_BITS, LN2_SIG, PI_SIG};
use crate::{Error, Int, Nat, Result};
use alloc::borrow::Cow;

#[derive(Clone, Copy, PartialEq, Eq)]
enum Function {
    Exp,
    Exp2,
    Expm1,
    Exprel,
    Exp2m1,
    Exp10m1,
    Ln,
    Log2,
    Log1p,
    Log1pmx,
    Log2p1,
    Log10p1,
    Sin,
    Cos,
    Tan,
    Sinpi,
    Cospi,
    Cosm1,
    CospiM1,
    Sinc,
    Sincpi,
    Atan,
    Asin,
    Acos,
    Sinh,
    Cosh,
    Coshm1,
    Sinhc,
    Tanhc,
    Asinhc,
    Tanh,
    Asinh,
    Acosh,
    Atanh,
    Sigmoid,
    Softplus,
    LogSigmoid,
    Logit,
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

mod blocks;
mod constants;
mod elementary;
mod error_function;
mod gamma;
mod hyperbolic;
mod inverse;
mod power;
mod probability;
mod relative;
mod shifted;
mod trigonometry;
mod two_over_pi;
mod zeta;
#[cfg(feature = "complex")]
pub(crate) use zeta::bernoulli_coefficients;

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
fn compute_constant<const PAR: bool>(half_pi: bool, n: u64) -> Int {
    if half_pi {
        let a = Int::from(atan_recip_scaled::<PAR>(5, n));
        let b = Int::from(atan_recip_scaled::<PAR>(239, n));
        a.mul_u64(8).sub(&b.mul_u64(2))
    } else {
        let (num, odd, power) = atan_series::<PAR>(n / 3 + 2, 9, false);
        Int::from(super::scaled_floor(
            &num.mul_u64(6).magnitude_ref(),
            &odd.mul(&power),
            n,
        ))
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
    get_constant::<false>(half_pi, w)
}

fn get_constant<const PAR: bool>(half_pi: bool, w: u64) -> Int {
    if w > CONST_BITS {
        return compute_constant::<PAR>(half_pi, w);
    }
    let sig: &[u64] = if half_pi { &PI_SIG } else { &LN2_SIG };
    let shift = CONST_BITS - w + u64::from(half_pi);
    let mut value = Nat::from_limbs(&sig[(shift / 64) as usize..]);
    value.shr_assign_bits(shift % 64);
    Int::from(value)
}

#[cfg(test)]
#[test]
fn certify_constant_tables() {
    // Bound the dyadic table error by one unit at its full precision.
    for (half_pi, sig) in [(false, &LN2_SIG[..]), (true, &PI_SIG[..])] {
        let reference = compute_constant::<false>(half_pi, CONST_BITS + 8);
        let table = Int::from(Nat::from_limbs(sig).shl(8 - u64::from(half_pi)));
        assert!(table.sub(&reference).abs().add_u64(20) <= Int::from(256));
    }
}

#[cfg(test)]
#[test]
fn certify_prime_log_tables() {
    use crate::float_mp::{PRIMES, SIGS};
    // Above the table, logarithm uses the AGM independently of these entries.
    // The full enclosure must lie within half a unit of the stored integer.
    let w = crate::float_mp_consts::PLOG_BITS + 48;
    for (&prime, sig) in PRIMES[1..].iter().zip(SIGS) {
        let x = Float::from_int(&Int::from_u64(prime), 6, RoundingMode::Nearest);
        let (mid, radius) = logarithm(&x, w).unwrap();
        let table = Int::from(Nat::from_limbs(sig)).mul_2k(48);
        assert!(
            table.sub(&mid).abs().add(&radius) < Int::ONE.mul_2k(47),
            "ln {prime}"
        );
    }
}

#[cfg(all(test, feature = "std"))]
#[test]
#[ignore = "print the prime log tables using the AGM above the embedded precision"]
fn regenerate_prime_log_tables() {
    use crate::float_mp::PRIMES;
    use crate::float_mp_consts::PLOG_BITS;
    use RoundingMode::*;

    std::println!("pub(crate) const PLOG_BITS: u64 = {PLOG_BITS};");
    for &prime in &PRIMES[1..] {
        let x = Float::from_int(&Int::from_u64(prime), 6, Nearest);
        let scaled = |mode| {
            x.checked_ln(PLOG_BITS + 64, mode)
                .unwrap()
                .checked_ldexp(PLOG_BITS)
                .unwrap()
                .round_to_int()
                .unwrap()
        };
        let sig = scaled(TowardNegative);
        assert_eq!(sig, scaled(TowardPositive), "ln {prime}");
        let words = sig.into_magnitude().into_limbs();
        std::println!("pub(crate) const LN_{prime}: [u64; {}] = [", words.len());
        for word in words {
            std::println!("    0x{word:016x},");
        }
        std::println!("];");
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
    perturb_sig(*neg, sig, i128::from(*exp), increase_magnitude, p, mode)
}

// Keep a wide exponent for leading terms such as −x²/2 and 1/|x|.
// Only the rounded value must have a representable normalized exponent.
fn perturb_sig(
    neg: bool,
    sig: &Nat,
    exp: i128,
    increase_magnitude: bool,
    p: u64,
    mode: RoundingMode,
) -> Result<Float> {
    let bits = sig.bit_len();
    if bits > p + 1 && sig.trailing_zeros() < bits - p - 1 {
        // The input is neither exact nor a tie at the target precision.
        // Its rounding is unchanged. Avoid copying a huge significand.
        return Float::round_sig(neg, Cow::Borrowed(sig), exp, p, mode).map(|(value, _)| value);
    }
    let shift = i128::from(p + 3) - i128::from(bits);
    let mut m = shifted_magnitude(sig, shift)?;
    if increase_magnitude {
        m.add_assign_u64(1);
    } else {
        m.sub_assign_u64_unchecked(1);
    }
    Float::round_sig(neg, Cow::Owned(m), exp - shift, p, mode).map(|(value, _)| value)
}

// A strict correction below |x|³ can only affect tie breaking
// once the cubic is smaller than the common rounding grid.
fn cubic(x: &Float, outward: bool, p: u64, mode: RoundingMode) -> Option<Result<Float>> {
    let e = top(x);
    let bits = x.precision() - x.significand().unwrap().trailing_zeros();
    let grid = e - i128::from(bits.max(p + 2)) + 1;
    (e < -1 && 3 * (e + 1) <= grid).then(|| perturb(x, outward, p, mode))
}

// Both paired APIs must allow the scalar shortcuts when either
// the first or second Taylor truncation can settle the rounding.
fn tiny_pair(e: i128, p: u64) -> bool {
    2 * (e + 1) < -i128::from(p) || 4 * (e + 1) + 2 <= -i128::from(p) - 2
}

// A dyadic Taylor truncation can land exactly on a rounding boundary
// thousands of bits before the next nonzero term. For 0 < t < 1/2,
// write the magnitude as L·(1 ± t²/d + r), L = 1, t or t²/2.
// In all cases 0 < r < t⁴. For sin, cos, atan and asinh use the
// alternating tail. For sinh, cosh, asin and atanh the terms after
// t²/d start at most at t⁴/5 and decrease with ratio ≤ t².
// For tan and tanh, integrate |f²(u)−u²|: 0 < f(u) < 2u gives
// |f(u)−u| < 4u³/3, hence |f²(u)−u²| < 4u⁴. The sign of
// f′(u)−(1 ± u²) is positive for both.
fn two_terms(
    sig: &Nat,
    exp: i128,
    negative: bool,
    op: Function,
    p: u64,
    mode: RoundingMode,
    limit: u64,
) -> Option<Result<Float>> {
    use Function::*;
    let e = exp + i128::from(sig.bit_len()) - 1;
    // Normalize L to [1,4) by factoring out a power of two.
    // The remaining leading value is ≥ 1/2 and the tail < 4t⁴.
    let tail = 4 * (e + 1) + 2;
    if tail > -i128::from(p) - 2 {
        return None;
    }
    let (d, power, add, neg): (u64, i128, bool, bool) = match op {
        Cos => (2, 0, false, false),
        Cosh => (2, 0, true, false),
        Sinc | Asinhc => (6, 0, false, false),
        Sinhc => (6, 0, true, false),
        Tanhc => (3, 0, false, false),
        Atan | Tanh => (3, 1, false, negative),
        Tan | Atanh => (3, 1, true, negative),
        Sin | Asinh => (6, 1, false, negative),
        Asin | Sinh => (6, 1, true, negative),
        Cosm1 => (12, 2, false, true),
        Coshm1 => (12, 2, true, false),
        _ => return None,
    };
    // t = M·2^(−b), M odd. The only possible odd denominator is 3.
    // Require the tail to be below both the rounding and dyadic grids.
    let tz = sig.trailing_zeros();
    let b = -exp - i128::from(tz);
    let shift = 2 * b + i128::from(d.trailing_zeros());
    let grid = shift + power * (b + e);
    if grid > i128::from(limit) || tail > -grid {
        return None;
    }
    let m = sig.shr(tz);
    let term = if d == 2 {
        m.square()
    } else {
        let (third, rem) = m.divmod_small(3);
        if rem != 0 {
            return None;
        }
        m.mul(&third)
    };
    let mut value = Nat::one().shl(shift as u64);
    if add {
        value.add_assign_limbs(term.as_limbs());
    } else {
        value.sub_assign_limbs(term.as_limbs());
    }
    let scale = match power {
        0 => 0,
        1 => {
            value = m.mul(&value);
            e
        }
        _ => {
            value = m.square().mul(&value);
            2 * e - 1
        }
    };
    Some(perturb_sig(neg, &value, scale - grid, true, p, mode))
}

// Near one, acos(1−d)=2 asin(sqrt(d/2)) and
// acosh(1+d)=2 asinh(sqrt(d/2)). If sqrt(2d) is exactly dyadic,
// the correction is strictly positive/negative and < (sqrt(2d))³.
fn endpoint(
    x: &Float,
    hyperbolic: bool,
    p: u64,
    mode: RoundingMode,
    limit: u64,
) -> Option<Result<Float>> {
    if top(x).abs() > 1 || x.precision() < 8 {
        return None;
    }
    let one = Float::from_int(&Int::ONE, 1, mode);
    let bits = (2 * p + 4).min(limit);
    let (d, exact) = if hyperbolic {
        x.sub_ternary(&one, bits, RoundingMode::Nearest)
    } else {
        one.sub_ternary(x, bits, RoundingMode::Nearest)
    };
    if exact != core::cmp::Ordering::Equal || d.is_zero() || top(&d) > -4 {
        return None;
    }
    let (root, exact) = d
        .scale_pow2(1)
        .sqrt_ternary((p + 1).min(limit), RoundingMode::Nearest);
    if exact != core::cmp::Ordering::Equal {
        return None;
    }
    cubic(&root, !hyperbolic, p, mode).or_else(|| {
        // The half-angle formula gives a second exact approximation
        // whenever the cubic coefficient is dyadic.
        two_terms(
            root.significand().unwrap(),
            i128::from(root.exponent().unwrap()) - 1,
            false,
            if hyperbolic {
                Function::Asinh
            } else {
                Function::Asin
            },
            p,
            mode,
            limit,
        )
        .map(|answer| answer.and_then(|y| y.checked_ldexp(1)))
    })
}

fn evaluate(x: &Float, op: Function, p: u64, mode: RoundingMode, limit: u64) -> Result<Float> {
    if !x.is_finite()
        || (matches!(op, Function::Ln | Function::Log2) && (x.is_zero() || x.is_sign_negative()))
    {
        return Err(Error::Domain);
    }
    if p > limit {
        return Err(Error::ResourceLimit);
    }
    if let Repr::Normal { sig, exp, neg } = &x.repr
        && let Some(value) = two_terms(sig, i128::from(*exp), *neg, op, p, mode, limit)
    {
        return value;
    }
    if matches!(
        op,
        Function::Sinh
            | Function::Cosh
            | Function::Coshm1
            | Function::Sinhc
            | Function::Tanhc
            | Function::Asinhc
            | Function::Tanh
            | Function::Asinh
            | Function::Acosh
            | Function::Atanh
    ) {
        return hyperbolic::evaluate_hyperbolic(x, op, p, mode, limit);
    }
    if matches!(op, Function::Asin | Function::Acos | Function::Atan) {
        return inverse::evaluate_inverse(x, op, p, mode, limit);
    }
    if matches!(
        op,
        Function::Sigmoid | Function::Softplus | Function::LogSigmoid | Function::Logit
    ) {
        return probability::transform(x, op, p, mode, limit);
    }
    if x.is_zero() {
        return Ok(match op {
            Function::Log1pmx | Function::Cosm1 | Function::CospiM1 => Float::zero(p),
            Function::Exp
            | Function::Exprel
            | Function::Exp2
            | Function::Cos
            | Function::Cospi
            | Function::Sinc
            | Function::Sincpi => Float::from_int(&Int::ONE, p, mode),
            _ => Float::zero_signed(x.is_sign_negative(), p),
        });
    }
    let e = top(x);
    match op {
        Function::Ln | Function::Log2 | Function::Log1p => {
            return elementary::logs(x, op, p, mode, limit);
        }
        Function::Exp | Function::Exp2 | Function::Expm1 => {
            return elementary::exps(x, op, p, mode, limit);
        }
        Function::Exprel => return relative::exprel(x, p, mode, limit),
        Function::Log1pmx => return relative::log1pmx(x, p, mode, limit),
        Function::Exp2m1 | Function::Exp10m1 => {
            return shifted::exps(x, op == Function::Exp10m1, p, mode, limit);
        }
        Function::Log2p1 | Function::Log10p1 => {
            return shifted::logs(x, op == Function::Log10p1, p, mode, limit);
        }
        Function::Sinc | Function::Sincpi if e <= -4 => {
            return trigonometry::small_sinc(x, op == Function::Sincpi, p, mode, limit);
        }
        Function::Cosm1 | Function::CospiM1 => {
            return trigonometry::difference::cosm1(x, op == Function::CospiM1, p, mode, limit);
        }
        Function::Sinpi | Function::Cospi | Function::Sincpi => {
            return trigonometry::pi_scaled(x, op, p, mode, limit);
        }
        _ => {}
    }
    // For |x| < 1/2, |sin(x)-x| and |tan(x)-x| are below |x|³,
    // while 0 < 1−cos(x) < |x|².
    if e < -1 {
        let bits = x.precision() - x.significand().unwrap().trailing_zeros();
        let grid = e - i128::from(bits.max(p + 2)) + 1;
        match op {
            Function::Sin | Function::Tan if 3 * (e + 1) <= grid => {
                return perturb(x, op == Function::Tan, p, mode);
            }
            Function::Cos if 2 * (e + 1) < -i128::from(p) => {
                return perturb(&Float::from_int(&Int::ONE, 1, mode), false, p, mode);
            }
            _ => {}
        }
    }
    trigonometry::circular(x, op, p, mode, limit)
}

// Divide the argument by 2^j to shorten the series, then undo it
// with squaring/double-angle formulas. Each stage costs two guard
// bits. Rectangular splitting costs O(√(p/j)) full multiplies,
// balanced by j doublings when j is about the cube root of p.
fn halvings(p: u64, extra: u64, limit: u64, exp: bool) -> u64 {
    // With the initial 24 guard bits the register-only series ends
    // at p=102 and multi-prime reduction starts at p=360. Between
    // these sizes, a few squarings shorten the direct recurrence.
    // Reserve a limb for the initial guard and the first 48-bit retry.
    // A later attempt beyond the table falls back to the direct series.
    const EXP_TABLE_LIMIT: u64 = crate::float_mp_consts::PLOG_BITS - 64;
    let start = if exp { 103 } else { 192 };
    if p < start || (exp && (360..=EXP_TABLE_LIMIT).contains(&p)) {
        return 0;
    }
    let split = if p >= 2048 {
        1u64 << ((p.ilog2() + 1) / 3)
    } else {
        p.isqrt() / 2
    };
    split.min(limit.saturating_sub(p + extra + 24) / 2)
}

fn reduction_bits(e: i128, limit: u64) -> Result<u64> {
    if e > i128::from(limit) {
        return Err(Error::ResourceLimit);
    }
    Ok(e.max(0) as u64)
}

// If both parts are smaller than half a unit in real scale, the
// fixed-point sum fits without constructing either |mid|+error or 2^w.
fn within_unit(mid: &Int, error: &Int, w: u64) -> bool {
    u64::from(mid.bit_len().max(error.bit_len())) < w || mid.abs().add(error) <= Int::ONE.mul_2k(w)
}

// x = q·C + r, with C either π/2 or ln(2). Any integer q works provided
// the *true* residual lies in [-1,1]. Each unit lost in C costs |q| units
// in the residual. Truncating the original input costs less than one unit.
fn reduce(x: &Float, w: u64, half_pi: bool) -> Result<Option<(Int, Int, Int)>> {
    let shift = i128::from(x.exponent().unwrap()) + i128::from(w);
    let a = Int::from(shifted_magnitude(x.significand().unwrap(), shift)?);
    let e = top(x);
    let (q, r) = if e < -2 {
        (Int::ZERO, a)
    } else if !half_pi && e <= 0 {
        // For |x| in [1/4,1) subtract ln 2, for [1,2) subtract
        // twice that. Either leaves |r| < 1 without a division.
        let c = constant(false, w);
        if e < 0 {
            (Int::ONE, a.sub(&c))
        } else {
            (Int::from(2), a.sub(&c.mul_2k(1)))
        }
    } else {
        let c = constant(half_pi, w);
        let q = a.add(&c.div_2k_trunc(1)).div_trunc(&c);
        let r = a.sub(&q.mul(&c));
        (q, r)
    };
    let error = q.mul_u64(constant_error(half_pi, w)).add_u64(1);
    if !within_unit(&r, &error, w) {
        return Ok(None);
    }
    Ok(Some(if x.is_sign_negative() {
        (-q, -r, error)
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
    if w <= 126 {
        return word_series(r, w, exponential);
    }
    series_large(r, w, exponential)
}

fn series_large(r: &Int, w: u64, exponential: bool) -> (Int, Int, u64) {
    let mag = r.magnitude_ref();
    if w >= 1152 && mag.bit_len() < w {
        return rectangular(r, &mag, w, exponential);
    }
    let mut even = Nat::one().shl(w);
    let mut odd = Nat::zero();
    let mut term = mag.as_ref().clone();
    let mut scratch = crate::ArithmeticScratch::new();
    let mut product = Nat::zero();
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
        scratch.mul_shr_into(&mut product, &term, &mag, w);
        term.assign_div_word(&product, k + 1);
    }
    unreachable!()
}

// Same Taylor recurrence, using registers when all partial sums fit in
// u128. Every term is at most S and each sum is below e·S < 3S.
fn word_series(r: &Int, w: u64, exp: bool) -> (Int, Int, u64) {
    let mag = r.to_i128().unwrap().unsigned_abs();
    let negative = r.is_negative();
    let mut term = mag;
    let mut even = 1u128 << w;
    let mut odd = 0;
    let mut k = 1;
    while term != 0 {
        if exp {
            if negative && k % 2 == 1 {
                even -= term;
            } else {
                even += term;
            }
        } else {
            let sum = if k % 2 == 0 { &mut even } else { &mut odd };
            if k & 2 != 0 {
                *sum -= term;
            } else {
                *sum += term;
            }
        }
        k += 1;
        term = product_shift(term, mag, w) / u128::from(k);
    }
    let odd = if negative {
        -(odd as i128)
    } else {
        odd as i128
    };
    (Int::from_u128(even), Int::from_i128(odd), 2 * k + 4)
}

// floor(x*y / 2^w) for x,y ≤ 2^w, w ≤ 126. Accumulate the middle
// limbs separately so their sum and the carry fit in u128.
#[inline]
fn product_shift(x: u128, y: u128, w: u64) -> u128 {
    if w < 64 {
        return (x * y) >> w;
    }
    let (xl, xh) = (u128::from(x as u64), x >> 64);
    let (yl, yh) = (u128::from(y as u64), y >> 64);
    if w < 96 {
        // The high product after dropping 64 bits fits in u128 here.
        return (xh * y + xl * yh + ((xl * yl) >> 64)) >> (w - 64);
    }
    let middle = xl * yh + xh * yl + ((xl * yl) >> 64);
    let high = xh * yh + (middle >> 64);
    (high << (128 - w)) | (u128::from(middle as u64) >> (w - 64))
}

#[test]
fn fixed_point_series_matches_multiprecision() {
    // Exercise limbs, carries, and the extreme allowed magnitudes.
    for w in 1..=126 {
        let unit = 1i128 << w;
        for a in [0, 1, unit / 3, unit / 2 + 1, unit - 1, unit] {
            for r in [Int::from_i128(a), Int::from_i128(-a)] {
                for exponential in [false, true] {
                    assert_eq!(
                        word_series(&r, w, exponential),
                        series_large(&r, w, exponential)
                    );
                }
            }
        }
    }
}

// For a block starting at k, build the numerator with successive word
// products: W[0] = 1, W[j] = W[j-1]·q(k+j) ± z^j. Dividing W[c−1]
// by the product of the c−1 denominators gives the entire polynomial.
// With alternating signs the partial sums are positive because the
// truncated powers decrease and each q is at least one.
fn factorial_blocks(powers: &[Nat], w: u64, alternating: bool, q: impl Fn(u64) -> u64) -> Nat {
    let c = powers.len() - 1;
    let mut scratch = crate::ArithmeticScratch::new();
    let mut result = Nat::zero();
    let mut leader = powers[0].clone();
    let mut poly = Nat::zero();
    let mut term = Nat::zero();
    let mut product = Nat::zero();
    let mut rem = Nat::zero();
    let mut base = 0u64;
    while !leader.is_zero() {
        // Copy the initial power into the retained buffer.
        poly.assign_div_word(&powers[0], 1);
        let mut den = Nat::one();
        for (j, power) in powers[..c].iter().enumerate().skip(1) {
            let d = q(base + j as u64);
            den.mul_assign_u64(d);
            poly.mul_assign_u64(d);
            if alternating && j % 2 == 1 {
                poly.sub_assign_limbs(power.as_limbs());
            } else {
                poly.add_assign_limbs(power.as_limbs());
            }
        }
        if base == 0 {
            scratch
                .div_rem_into(&mut result, &mut rem, &poly, &den)
                .unwrap();
        } else {
            scratch.mul_shr_into(&mut product, &leader, &poly, w);
            scratch
                .div_rem_into(&mut term, &mut rem, &product, &den)
                .unwrap();
            if alternating && base % 2 == 1 {
                // c is odd and ≥3. The first block is ≥1/2, and
                // subsequent blocks have magnitude at most 2·(1/8)^i.
                result.sub_assign_limbs(term.as_limbs());
            } else {
                result.add_assign_limbs(term.as_limbs());
            }
        }
        base += c as u64;
        den.mul_assign_u64(q(base));
        if base == c as u64 {
            scratch
                .div_rem_into(&mut leader, &mut rem, &powers[c], &den)
                .unwrap();
        } else {
            scratch.mul_shr_into(&mut product, &leader, &powers[c], w);
            scratch
                .div_rem_into(&mut leader, &mut rem, &product, &den)
                .unwrap();
        }
    }
    result
}

#[test]
fn word_weighted_blocks_match_full_denominators() {
    for (w, gap) in [(511, 1), (1024, 6), (2048, 11), (4096, 123), (8192, 32)] {
        let z = Nat::one()
            .shl(w - gap)
            .checked_sub(&Nat::from_u64(37))
            .unwrap();
        let c = super::rect_block_width(w / gap + 1);
        let powers = super::scaled_powers(&z, w, c);
        for q in [
            |k: u64| k,
            |k: u64| (2 * k - 1) * (2 * k),
            |k: u64| (2 * k) * (2 * k + 1),
        ] {
            for alternating in [false, true] {
                assert_eq!(
                    factorial_blocks(&powers, w, alternating, q),
                    super::power_series_rect(w, c, &powers, alternating, false, |_| 1, q)
                );
            }
        }
    }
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
// computed leaders are lower bounds and z ≤ 2^-gap.
fn block_powers(z: Nat, w: u64) -> (alloc::vec::Vec<Nat>, u64) {
    use super::rect_block_width;
    let gap = w - z.bit_len();
    let terms = w / gap + 1;
    let c = rect_block_width(terms);
    let mut powers = alloc::vec::Vec::with_capacity(c + 1);
    powers.push(Nat::one().shl(w));
    powers.push(z);
    let mut scratch = crate::ArithmeticScratch::new();
    let mut product = Nat::zero();
    for j in 2..=c {
        // Squaring every other step is safe: z itself is exact and,
        // for j ≥ 4, both factors are ≤1/4, giving error <1+2/4+2/4.
        scratch.mul_into(&mut product, &powers[j / 2], &powers[j.div_ceil(2)]);
        powers.push(product.shr(w));
    }
    drop(product);
    drop(scratch);
    let blocks = terms.div_ceil(c as u64);
    let error = blocks * (2 * c as u64 + 9) + 8;
    (powers, error)
}

fn rectangular(r: &Int, mag: &Nat, w: u64, exponential: bool) -> (Int, Int, u64) {
    let z = if exponential {
        mag.clone()
    } else {
        mag.square().shr(w)
    };
    if exponential && w - z.bit_len() >= 16 {
        let (sum, error) = blocks::exponential(z, w, r.is_negative());
        return (Int::from(sum), Int::ZERO, error);
    }
    let (powers, error) = block_powers(z, w);
    let sum = |alternating, q: fn(u64) -> u64| factorial_blocks(&powers, w, alternating, q);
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

mod logarithms;

// x = 2^e·m, 1 ≤ m < 2. Replacing m by its truncation costs < 1 unit
// in ln(m). Then y = (m-1)/(m+1) ≤ 1/3, so rounding down y costs < 3
// units in 2·atanh(y). Truncating y² and each subsequent multiplication
// keeps the error of the odd powers below 2 units (1 + 1/3 + 2/9 < 2).
// Each divided term costs < 3 units and the tail after a zero power
// costs < 2/(1-1/9) units, before doubling.
fn logarithm(x: &Float, w: u64) -> Result<(Int, Int)> {
    if (64..=96).contains(&w)
        && let [a] = x.significand().unwrap().as_limbs()
    {
        return Ok(logarithms::word(*a, top(x), w));
    }
    let m = shifted_magnitude(
        x.significand().unwrap(),
        i128::from(w + 1) - i128::from(x.precision()),
    )?;
    if w > crate::float_mp_consts::PLOG_BITS {
        return log_agm(m, top(x), w);
    }
    if w >= 96 {
        return Ok(logarithms::reduced(&m, top(x), w));
    }
    let unit = Nat::one().shl(w);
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

// Geometric half of an AGM iteration for two positive w-bit values.
// Their significand product has 2w or 2w−1 bits. For an odd exponent a
// single shift gives an even exponent while keeping either valid width.
// Truncating a half-integer radicand preserves the floor of its square
// root, so the only rounding is downward to a w-bit geometric mean.
fn geometric_mean_down(
    a: &Float,
    b: &mut Float,
    product: &mut Nat,
    scratch: &mut crate::ArithmeticScratch,
) {
    debug_assert_eq!(a.precision(), b.precision());
    let Repr::Normal { sig, exp, .. } = &mut b.repr else {
        unreachable!()
    };
    scratch.mul_into(product, a.significand().unwrap(), sig);
    // w < 2^30 and m < 2^(w+1), so both exponents are in [−2w, 0].
    *exp += a.exponent().unwrap();
    if *exp & 1 != 0 {
        if product.bit_len() == 2 * a.precision() {
            product.shr_assign_bits(1);
            *exp += 1;
        } else {
            product.mul_assign_u64(2);
            *exp -= 1;
        }
    }
    *exp /= 2;
    scratch.isqrt_into(sig, product);
    debug_assert_eq!(sig.bit_len(), a.precision());
}

#[test]
fn geometric_mean_uses_the_full_product() {
    use RoundingMode::TowardNegative as down;
    let mut scratch = crate::ArithmeticScratch::new();
    let mut product = Nat::zero();
    for w in [7, 64, 65, 256, 16_425, 32_768] {
        // Odd product exponents require either a left or right shift,
        // depending on the leading bit. Include a nonzero discarded bit.
        for (x, y) in [(1., 0.5), (0.75, 0.375), (0.625, 0.625), (1., 1.)] {
            let a = Float::from_f64(x, w, down).next_up();
            let mut b = Float::from_f64(y, w, down).next_up();
            let expected = a.mul(&b, 2 * w, down).sqrt(w, down);
            geometric_mean_down(&a, &mut b, &mut product, &mut scratch);
            assert_eq!(b, expected, "{x}, {y} at {w} bits");
        }
    }
}

// Return the rounded mean D and iteration count for AGM(1, 1/m).
fn log_agm_mean(m: Nat, w: u64) -> Result<(Float, u64)> {
    use RoundingMode::TowardNegative as down;
    let mut a = Float::from_int(&Int::ONE, w, down);
    let mut b = a.div(&Float::from_int(&Int::from(m), w + 1, down), w, down);
    let mut n = 0;
    let mut scratch = crate::ArithmeticScratch::new();
    let mut product = Nat::zero();
    let mut sums = crate::FloatScratch::new();
    let mut next = Float::zero(w);
    // Both means are monotone and homogeneous. With u=2^(1−w),
    // each computed component therefore lies between (1−u)^(n+1)
    // times its ideal value and that value (one rounding per step).
    loop {
        sums.add_into(&mut next, &a, &b, down)?;
        next.checked_ldexp_assign(-1)?;
        geometric_mean_down(&a, &mut b, &mut product, &mut scratch);
        core::mem::swap(&mut a, &mut next);
        n += 1;
        sums.sub_into(&mut next, &a, &b, down)?;
        if next.is_zero() || top(&next) < top(&a) - i128::from(w.div_ceil(2)) - 1 {
            // |a−b| ≤ 2^(-w/2)·a, including rounding of the difference.
            // For A=(a+b)/2, G=√(ab), A−G=(a−b)²/(4(A+G)) ≤ 2^-w A.
            // One arithmetic mean gives full precision without another
            // product and square root. Write D for its rounded-down value.
            sums.add_into(&mut next, &a, &b, down)?;
            next.checked_ldexp_assign(-1)?;
            return Ok((next, n));
        }
        if n >= 2 * u64::from(w.ilog2()) + 8 {
            return Err(Error::ResourceLimit);
        }
    }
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
    let (mean, n) = log_agm_mean(m, w)?;
    // The ideal AGM lies between (1−2^-w)D and D/(1−u)^(n+2).
    // For P approximating π/2, |P−π/2| ≤ E·2^-w and P ≥ 1.
    // Thus I relative to P/D is at least 1−(2n+4+E)·2^-w
    // by Bernoulli, and at most 1+(2E+2)·2^-w by the geometric bound.
    // Use one integer division and charge its truncation to the radius.
    let err = constant_error(true, w);
    let relative = (2 * n + 4 + err).max(2 * err + 2);
    let Repr::Normal { sig, exp, .. } = mean.repr else {
        unreachable!()
    };
    let q = constant(true, w)
        .mul_2k(exp.unsigned_abs())
        .div_trunc(&Int::from(sig));
    let factor = Int::from_i128(e - i128::from(w) - 2);
    let radius = q
        .add_u64(1)
        .mul_u64(relative)
        .div_2k_trunc(w)
        .add(&factor.abs().mul_u64(2))
        .add_u64(4); // division, radius truncation, integral and input errors
    Ok((q.add(&factor.mul(&constant(false, w))), radius))
}

// Divide an enclosure by x or πx, factoring out 2^top(x).
// The true remaining divisor has magnitude ≥ 1. In units of 2^-w,
// truncating |x|/2^top(x) costs < 1. Multiplying it by π costs
// < 4 + 4·err + 1 including the initial truncation and final shift.
fn divide_argument(
    x: &Float,
    half_pi: Option<&Int>,
    mid: Int,
    radius: Int,
    w: u64,
) -> Result<(Int, Int, i128)> {
    let m = shifted_magnitude(
        x.significand().unwrap(),
        i128::from(w + 1) - i128::from(x.precision()),
    )?;
    let mut divisor = Int::from_sign_magnitude(sign_of(x.is_sign_negative()), m);
    let mut error = 1;
    if let Some(c) = half_pi {
        divisor = divisor.mul(c).div_2k_trunc(w - 1);
        error = 5 + 4 * constant_error(true, w);
    }
    // The unrounded quotient has magnitude < |q|+1, so the divisor
    // uncertainty adds at most (|q|+1)·error/2^w to the numerator radius.
    // Charge one unit each for truncating the quotient and the bound.
    let q = mid.mul_2k(w).div_trunc(&divisor);
    let extra = q.abs().add_u64(1).mul_u64(error).div_2k_trunc(w);
    Ok((q, radius.add(&extra).add_u64(2), -top(x)))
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
