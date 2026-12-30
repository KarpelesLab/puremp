//! Additional constants in the fixed-point scale of the certified evaluator.
use super::*;
use crate::float::scaled_floor;

impl Float {
    constant_methods!(
        tau,
        checked_tau,
        checked_tau_with_limit,
        tau_bounds,
        false,
        "Returns the full circle constant τ = 2π, correctly rounded."
    );
    constant_methods!(
        sqrt_pi,
        checked_sqrt_pi,
        checked_sqrt_pi_with_limit,
        sqrt_pi_bounds,
        false,
        "Returns √π, correctly rounded."
    );
    constant_methods!(
        inv_pi,
        checked_inv_pi,
        checked_inv_pi_with_limit,
        inv_pi_bounds,
        false,
        "Returns 1/π, correctly rounded."
    );
    constant_methods!(
        golden_ratio,
        checked_golden_ratio,
        checked_golden_ratio_with_limit,
        golden_ratio_bounds,
        false,
        "Returns the golden ratio φ = (1 + √5)/2, correctly rounded."
    );
    constant_methods!(
        apery,
        checked_apery,
        checked_apery_with_limit,
        apery_bounds,
        false,
        "Returns Apéry’s constant ζ(3), correctly rounded."
    );
}

fn tau_bounds<const PAR: bool>(w: u64) -> Result<(Int, Int)> {
    let (p, r) = pi_bounds::<PAR>(w)?;
    Ok((p.mul_2k(1), r.mul_2k(1)))
}

// Both functions have derivative of magnitude ≤ 1 between π and
// its fixed-point approximation (both ≥ 1). The integer floor of
// the square root or the quotient loses less than one more unit.
fn sqrt_pi_bounds<const PAR: bool>(w: u64) -> Result<(Int, Int)> {
    let (p, r) = pi_bounds::<PAR>(w)?;
    Ok((p.mul_2k(w).isqrt(), r.add_u64(1)))
}

fn inv_pi_bounds<const PAR: bool>(w: u64) -> Result<(Int, Int)> {
    let (p, r) = pi_bounds::<PAR>(w)?;
    Ok((Int::ONE.mul_2k(2 * w).div_trunc(&p), r.add_u64(1)))
}

fn golden_ratio_bounds<const PAR: bool>(w: u64) -> Result<(Int, Int)> {
    // The outer division by two preserves the inner floor.
    let x = Int::from(5).mul_2k(2 * w).isqrt();
    Ok((x.add(&Int::ONE.mul_2k(w)).div_2k_trunc(1), Int::ONE))
}

// Amdeberhan–Zeilberger's series for 64 ζ(3). At k > 0 the
// factorial factor is multiplied by k^5 / (4k+2)^5. Each node
// returns its product P/Q and its weighted prefix sum T/Q.
fn apery_split(a: u64, b: u64) -> (Int, Int, Int) {
    if b - a == 1 {
        if a == 0 {
            return (Int::ONE, Int::ONE, Int::from(77));
        }
        let p = Int::from_u64(a).pow(5);
        let q = Int::from_u64(4 * a + 2).pow(5);
        // w < 2^30 gives a < 2^27, so the quadratic fits in u64.
        let t = p.mul_u64((205 * a + 250) * a + 77);
        return (p, q, if a % 2 == 0 { t } else { t.neg() });
    }
    let m = (a + b) / 2;
    let (p, q, t) = apery_split(a, m);
    let (u, v, z) = apery_split(m, b);
    (p.mul(&u), q.mul(&v), t.mul(&v).add(&p.mul(&z)))
}

fn apery_bounds<const PAR: bool>(w: u64) -> Result<(Int, Int)> {
    // The factorial ratio decreases by at least 2^10 per step and
    // the quadratic grows by less than 7. The alternating tail is
    // bounded by the first omitted term ≤ 9(k+1)^2 · 2^(-10k).
    // With d the bit length of w, k+1 ≤ 2^(d+1).
    let d = u64::from(w.ilog2() + 1);
    let k = (w + 2 * d + 8).div_ceil(10);
    let (_, q, t) = apery_split(0, k);
    let m = scaled_floor(&t.into_magnitude(), &q.into_magnitude(), w).shr(6);
    Ok((Int::from(m), Int::from(2)))
}

use crate::rational::bernoulli::tangent_numbers;

// These series need a table of exact tangent numbers. Bound both
// the table size and the work of constructing it.
const SERIES_BITS: u64 = 32_768;

macro_rules! exponential_constant {
    ($name:ident, $checked:ident, $limited:ident, $log:ident, $doc:literal) => {
        #[doc = $doc]
        ///
        /// Panics if the rounding cannot be certified within 32,768
        /// working bits.
        pub fn $name(precision: u64, mode: RoundingMode) -> Float {
            Self::$limited(precision, mode, SERIES_BITS)
                .expect(concat!(stringify!($name), " evaluation failed"))
        }

        #[doc = $doc]
        ///
        /// Returns [`Error::ResourceLimit`] if the default budget of
        /// 4096 extra bits or the ceiling of 32,768 bits does not suffice.
        pub fn $checked(precision: u64, mode: RoundingMode) -> Result<Float> {
            Self::$limited(precision, mode, precision.max(1).saturating_add(EXTRA_BITS))
        }

        #[doc = $doc]
        ///
        /// Returns [`Error::ResourceLimit`] if the rounding cannot be
        /// certified within `max_work_bits` fractional bits (at most
        /// 32,768). Exact integer products can be wider.
        pub fn $limited(precision: u64, mode: RoundingMode, max_work_bits: u64) -> Result<Float> {
            let p = precision.max(1);
            refine(p, max_work_bits.min(SERIES_BITS), |w| {
                if w < 16 {
                    return Ok(None);
                }
                let (m, r) = $log(w)?;
                let Some((lo, hi, e)) = power::exp_interval(&m, &r, w)? else {
                    return Ok(None);
                };
                agree_bounds(lo, hi, e, p, mode)
            })
        }
    };
}

impl Float {
    exponential_constant!(
        glaisher,
        checked_glaisher,
        checked_glaisher_with_limit,
        log_glaisher,
        "Returns the Glaisher–Kinkelin constant A, correctly rounded."
    );
}

// For a block of power-of-two length return the exact product of
// i = a..a+n (replace 0 by 1), and the leading w bits and shift of
// an approximation to the product of i^(i−a). On the right the latter
// needs a factor (product of i)^(n/2). Each truncation changes the
// logarithm by ≤ 2/S where S = 2^w. Repeated squaring counts n/2−1
// such errors with multiplicity, and the final combination adds one.
// Thus every level costs ≤ N/S in the logarithm at the root.
fn hyperfactorial(a: u64, n: u64, w: u64) -> (Nat, Nat, u64) {
    if n == 1 {
        return (Nat::from_u64(a.max(1)), Nat::one(), 0);
    }
    let h = n / 2;
    let (p, x, u) = hyperfactorial(a, h, w);
    let (q, y, v) = hyperfactorial(a + h, h, w);
    let mut z = q.clone();
    let mut shift = 0;
    for _ in 0..h.ilog2() {
        z = z.square();
        let drop = z.bit_len().saturating_sub(w);
        z.shr_assign_bits(drop);
        shift = 2 * shift + drop;
    }
    z = z.mul(&x.mul(&y));
    let drop = z.bit_len().saturating_sub(w);
    (p.mul(&q), z.shr(drop), u + v + shift + drop)
}

fn log_glaisher(w: u64) -> Result<(Int, Int)> {
    let n = w.div_ceil(3).next_power_of_two();
    let k = u64::from(n.ilog2());
    let m = w.div_ceil(9) + 2;
    let (_, sig, shift) = hyperfactorial(0, n, w);
    // Subtract n(n−1)/2 log n exactly in the exponent.
    let exp = shift as i64 - (k * n * (n - 1) / 2) as i64;
    let bits = sig.bit_len();
    let x = Float::from_int_exp(&Int::from(sig), exp, bits, RoundingMode::Nearest);
    let (mut mid, mut radius) = logarithm(&x, w)?;
    let (l, r) = ln2_bounds::<false>(w)?;
    mid += &Int::from_u64(n * n).mul_2k(w - 2);
    mid -= &l.mul_u64(k).div_trunc(&Int::from(12));
    radius += &r.mul_u64(k).add_u64(n * k + 1);

    // Euler–Maclaurin corrections B_{2j}/(2j(2j−1)(2j−2)n^(2j−2)).
    // The integrated periodic Bernoulli remainder is bounded by
    // the last included correction since |B_{2m}({x})| ≤ |B_{2m}|.
    for (j, t) in (1..=m).zip(tangent_numbers(m)).skip(1) {
        let den = Int::ONE
            .mul_2k(2 * j)
            .sub_u64(1)
            .mul_u64((2 * j - 1) * (2 * j - 2))
            .into_magnitude();
        let power = 2 * j + k * (2 * j - 2);
        let term = Int::from(if power <= w {
            scaled_floor(&t, &den, w - power)
        } else {
            t.shr(power - w).div_rem(&den).unwrap().0
        });
        if j % 2 == 0 {
            mid -= &term;
        } else {
            mid += &term;
        }
        if j == m {
            radius += &term;
        }
    }
    // m−1 truncations and one unit for the rounded remainder bound.
    Ok((mid, radius.add_u64(m)))
}
