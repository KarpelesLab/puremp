//! Short critical-line sums. The integer part of the Euler–Maclaurin
//! expansion often dominates the cost of a sign test at large heights.
//! Use 123 fractional bits for these terms, including their s derivatives.
//! The endpoint, integral and remainder still use the general evaluator.
use super::{B, Down, Float, Pair, Powers, Result, Sum, Up};
use crate::{Int, float::product_shift};
use alloc::{vec, vec::Vec};

const S: i128 = 1 << 123;
const HALF_PI: u128 = 0x0c90_fdaa_2216_8c23_4c4c_6628_b80d_c1cd;
const TWO_OVER_PI: u128 = 0x0517_cc1b_7272_20a9_4fe1_3abe_8fa9_a6ee;

// Exact floors of S/j! by nested integer division.
const FACT: [u128; 35] = {
    let mut a = [S as u128; 35];
    let mut i = 1;
    while i < a.len() {
        a[i] = a[i - 1] / i as u128;
        i += 1;
    }
    a
};

fn mul(x: i128, y: i128) -> i128 {
    let z = product_shift(x.unsigned_abs(), y.unsigned_abs(), 123) as i128;
    if (x < 0) == (y < 0) { z } else { -z }
}

// The only inputs are finite and nonzero with at most 127 significant
// bits, and their scaled magnitudes are less than 2^127.
fn fixed(x: &Float, bits: i64) -> u128 {
    let m = x.significand().unwrap().to_u128().unwrap();
    let shift = x.exponent().unwrap() + bits;
    if shift < 0 { m >> -shift } else { m << shift }
}

// All errors are in units of 1/S. For 2 ≤ j ≤ 2^19 we have log j < 14.
// L misses S log j by < 1 and TWO_OVER_PI misses 2S/π by < 1. Thus
// floor(L·TWO_OVER_PI/S) has error < 16. Multiply by |t| ≤ 65536,
// exact at scale 2^110, losing < 1 more unit. We only need the result
// modulo 4S, so discarding integer bits above the quadrant is exact.
// The quarter-turn argument error is < 16 |t| + 1. Multiplication by π/2
// after reduction, including the constant and product floors, gives
// angular error < 2^21 (2^17 for |t| ≤ 4096), even at a quadrant tie.
fn rotation(t: u128, log: u128) -> (i128, i128) {
    let rate = product_shift(log, TWO_OVER_PI, 123);
    let q = product_shift(t, rate, 110);
    let k = (q.wrapping_add((S / 2) as u128) >> 123) & 3;
    let r = (q & (S - 1) as u128) as i128;
    let r = if r >= S / 2 { r - S } else { r };
    let x = product_shift(r.unsigned_abs(), HALF_PI, 123);
    let square = product_shift(x, x, 123);
    // |x/S| ≤ π/4. Both alternating Horner polynomials have
    // intermediates in [0,1]. With exact square the factorial and
    // product floors cost ≤ 2 per step. Replacing the square by
    // its floor costs ≤ 1 more per step. The two Taylor tails
    // are bounded by 1/35! < 1/S. Total evaluation error < 64.
    let mut c = FACT[34];
    let mut h = FACT[33];
    for i in (0..=32).rev().step_by(2) {
        c = FACT[i] - product_shift(square, c, 123);
        if i != 32 {
            h = FACT[i + 1] - product_shift(square, h, 123);
        }
    }
    let c = c as i128;
    let h = product_shift(x, h, 123) as i128;
    let h = if r < 0 { -h } else { h };
    match k {
        0 => (c, h),
        1 => (-h, c),
        2 => (-c, -h),
        _ => (h, -c),
    }
}

// These two directed floors depend only on the integer base. In
// repeated sign tests only the rotation changes with the height.
fn compute_constants(j: usize) -> Result<(u128, i128)> {
    let x = Float::from_f64(j as f64, 20, Down);
    let log = fixed(&x.checked_ln(127, Down)?, 123);
    let amp = fixed(&x.checked_recip_sqrt(123, Down)?, 123) as i128;
    Ok((log, amp))
}

fn constants(j: usize) -> Result<(u128, i128)> {
    // Lazily allocate blocks of 128 odd bases, reserving slot 0 for 2.
    // Bound the shared cache at 32768 entries, even for long periods.
    // No lock is held while evaluating the real functions.
    #[cfg(feature = "std")]
    if j < 65536 {
        use std::sync::OnceLock;
        type Slot = OnceLock<(u128, i128)>;
        static TABLE: [OnceLock<Vec<Slot>>; 256] = [const { OnceLock::new() }; 256];
        debug_assert!(j == 2 || j % 2 == 1);
        let i = (j - 1) / 2;
        let block = TABLE[i / 128].get_or_init(|| vec![Slot::new(); 128]);
        let slot = &block[i % 128];
        if let Some(&v) = slot.get() {
            return Ok(v);
        }
        let v = compute_constants(j)?;
        let _ = slot.set(v);
        return Ok(v);
    }
    compute_constants(j)
}

#[derive(Clone, Copy, Default)]
struct Term {
    re: i128,
    im: i128,
    log: i128,
}

pub(super) struct Short {
    height: u128,
    negative: bool,
    saved: Vec<Term>,
}

impl Short {
    pub(super) fn new(s: &Pair, n: usize) -> Option<Self> {
        let t = &s.1.lo;
        if !(32..=524288).contains(&n)
            || t.precision() > 96
            || t.exponent()? < -110
            || s.0.lo != Float::from_f64(0.5, 1, Down)
        {
            return None;
        }
        Some(Self {
            height: fixed(t, 110),
            negative: t.is_sign_negative(),
            saved: vec![Term::default(); n / 2 + 1],
        })
    }

    // A prime term has complex error < 2^23 by the rotation bound,
    // the 1-Lipschitz property of sine and cosine, and the amplitude
    // and product floors. For j ≥ 2 its true magnitude is ≤ 1/√2.
    // With k prime factors the error is at most k·2^23 + 3(k−1).
    // Indeed all computed magnitudes are still below 1, so multiplying
    // two terms adds their errors and < 3 from the four product floors.
    // Here k ≤ 19, giving < 2^28 error and ≤ 19 in the log. The
    // derivative −log(j) j^(-s) therefore has error < 2^32.
    // For |t| ≤ 4096 the prime bound is 2^19 and the final two
    // bounds improve to 2^24 and 2^28 by the same argument.
    fn term(&mut self, powers: &Powers, j: usize) -> Result<Term> {
        if j == 1 {
            return Ok(Term {
                re: S,
                im: 0,
                log: 0,
            });
        }
        if let Some(&v) = self.saved.get(j)
            && v.log != 0
        {
            return Ok(v);
        }
        let p = powers.divisor(j);
        let v = if p != 0 {
            let a = self.term(powers, p)?;
            let b = self.term(powers, j / p)?;
            Term {
                re: mul(a.re, b.re) - mul(a.im, b.im),
                im: mul(a.re, b.im) + mul(a.im, b.re),
                log: a.log + b.log,
            }
        } else {
            let (log, amp) = constants(j)?;
            let (c, h) = rotation(self.height, log);
            Term {
                re: mul(c, amp),
                im: mul(if self.negative { h } else { -h }, amp),
                log: log as i128,
            }
        };
        if let Some(slot) = self.saved.get_mut(j) {
            *slot = v;
        }
        Ok(v)
    }

    pub(super) fn sum(
        &mut self,
        powers: &Powers,
        residue: u64,
        q: u64,
        m: u64,
        w: u64,
        derivative: bool,
    ) -> Result<(Sum, Pair)> {
        // At w ≤ 96 we have m ≤ 16416. For j ≥ 1 both 1/√j
        // and (log j)/√j are ≤ 1 (the latter peaks at 2/e).
        // Accumulate at scale 2^112, losing < 2^11 units per term.
        // Even including errors all integer sums are below 2^127.
        debug_assert!(m <= 16416 && residue <= q);
        let mut re = 0;
        let mut im = 0;
        let mut dr = 0;
        let mut di = 0;
        for k in 0..m - 1 {
            let v = self.term(powers, (residue + k * q) as usize)?;
            re += v.re >> 11;
            im += v.im >> 11;
            if derivative {
                dr -= mul(v.re, v.log) >> 11;
                di -= mul(v.im, v.log) >> 11;
            }
        }
        let endpoint = self.term(powers, (residue + (m - 1) * q) as usize)?;
        let enclosure = |x: i128, error: i128, shift: i64| B {
            lo: Float::from_int_exp(&Int::from_i128(x - error), shift, w, Down),
            hi: Float::from_int_exp(&Int::from_i128(x + error), shift, w, Up),
        };
        let extra = if self.height > 4096 << 110 { 4 } else { 0 };
        let value = |x| enclosure(x, i128::from(m) << (14 + extra), -112);
        let slope = |x| enclosure(x, i128::from(m) << (18 + extra), -112);
        let end = |x| enclosure(x, 1 << (24 + extra), -123);
        Ok((
            Sum {
                value: (value(re), value(im)),
                slope: derivative.then(|| (slope(dr), slope(di))),
            },
            (end(endpoint.re), end(endpoint.im)),
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::RoundingMode::Nearest;

    #[test]
    fn quarter_turn_constants_and_carries() -> Result<()> {
        let p = 192;
        let two = Float::from_f64(2., p, Nearest);
        let check = |v: u128, lo: Float, hi: Float| {
            let f = |n| Float::from_int_exp(&Int::from_u128(n), -123, p, Nearest);
            assert!(f(v) < lo && hi < f(v + 1));
        };
        let l = Float::checked_pi(p, Down)?;
        let h = Float::checked_pi(p, Up)?;
        check(HALF_PI, l.checked_ldexp(-1)?, h.checked_ldexp(-1)?);
        check(
            TWO_OVER_PI,
            two.checked_div(&h, p, Down)?,
            two.checked_div(&l, p, Up)?,
        );
        let values = [1, S as u128, HALF_PI, (1 << 125) - 1, (1 << 127) - 1];
        for x in values {
            for y in values {
                let z = Int::from_u128(x).mul(&Int::from_u128(y));
                for w in [110, 123] {
                    assert_eq!(
                        Some(product_shift(x, y, w)),
                        z.div_2k_trunc(w).mod_2k(128).to_u128()
                    );
                }
            }
        }
        Ok(())
    }

    #[test]
    fn reusable_constants_at_block_boundaries() -> Result<()> {
        for j in [2, 3, 5, 251, 257, 263, 509, 521, 65521, 65537, 524287] {
            let direct = compute_constants(j)?;
            assert_eq!(constants(j)?, direct);
            assert_eq!(constants(j)?, direct);
        }
        Ok(())
    }

    #[test]
    fn compare_prime_and_composite_powers() -> Result<()> {
        let powers = Powers::new(524288, 96, true, true);
        let p = 192;
        let half = Float::from_f64(0.5, 96, Nearest);
        for t in [
            -65536., -4096., -1023.875, -0.0625, 1., 128., 4095.75, 4096., 32768.125, 65536.,
        ] {
            let height = Float::from_f64(t, 96, Nearest);
            let mut short = Short::new(&(B::point(&half), B::point(&height)), 524288).unwrap();
            for j in [
                1, 2, 3, 5, 16, 97, 255, 1024, 12345, 32749, 32768, 65537, 524287, 524288,
            ] {
                let term = short.term(&powers, j)?;
                let base = Float::from_f64(j as f64, p, Nearest);
                let log = base.checked_ln(p, Nearest)?;
                let amp = base.checked_recip_sqrt(p, Nearest)?;
                let (s, c) = height
                    .neg()
                    .mul(&log, p, Nearest)
                    .checked_sin_cos(p, Nearest)?;
                let check = |x, y: Float, units| {
                    let f = |v| Float::from_int_exp(&Int::from_i128(v), -123, p, Nearest);
                    assert!(f(x).sub(&y, p, Nearest).abs() <= f(units), "{t} {j}");
                };
                check(term.log, log, 19);
                let units = if t.abs() > 4096. { 1 << 28 } else { 1 << 24 };
                check(term.re, c.mul(&amp, p, Nearest), units);
                check(term.im, s.mul(&amp, p, Nearest), units);
            }
        }
        Ok(())
    }
}
