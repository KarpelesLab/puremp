//! Taylor evaluation near zero. Keep the integer summatory function
//! separate from the logarithmic moments through final rounding.
use super::{B, C, Float, Int, Nearest, Pair, Result, RoundingMode, Up, mul, rounded, zero};
use alloc::{vec, vec::Vec};

mod cancellation;

const ORDER: usize = 32;
const MAX_PRODUCTS: usize = 1 << 23;
const SYMBOL_BUDGET: usize = 1 << 21;
type Entry<'a> = (usize, &'a Int);

fn sum(a: &[Entry<'_>]) -> Int {
    if a.len() <= 16 {
        return a.iter().map(|&(_, c)| c).sum();
    }
    let (l, r) = a.split_at(a.len() / 2);
    sum(l).add(&sum(r))
}

// M_k = Σ a(n) ln(n)^k for k=1,…,degree. Stream each coefficient
// through all powers to need only one log per active index.
fn moments(a: &[Entry<'_>], degree: usize, w: u64) -> Result<Vec<B>> {
    let mut moments = vec![B::integer(0, w); degree];
    for &(j, c) in a {
        let n = B::integer(j as u64, w).lo;
        let log = B::at(|m| n.checked_ln(w, m))?;
        let mut v = B::at(|m| Ok(Float::from_int(c, w, m)))?;
        for moment in &mut moments {
            v = v.mul(&log)?;
            *moment = moment.add(&v);
        }
    }
    Ok(moments)
}

struct Expansion<'a> {
    terms: Vec<Entry<'a>>,
    s: &'a C,
    constant: Float,
    // Σ_{n>1} |a(n)| ≤ 2^size, 16 (|Re s| + |Im s|) ≤ 2^(−decay).
    size: i64,
    decay: i64,
    vanished: u64,
    symbols: usize,
}

impl Expansion<'_> {
    fn correction(&mut self, degree: usize, w: u64) -> Result<Pair> {
        let z = (
            B::point(&self.s.re.round(w, Nearest).neg()),
            B::point(&self.s.im.round(w, Nearest).neg()),
        );
        let diagonal = self.s.re.abs() == self.s.im.abs();
        let mut power = (B::integer(1, w), B::integer(0, w));
        let mut delta = zero(w);
        for (i, mut moment) in moments(&self.terms, degree, w)?.into_iter().enumerate() {
            let k = i + 1;
            let (x, y) = mul(&power, &z)?;
            let divisor = B::integer(k as u64, w);
            power = (x.div(&divisor)?, y.div(&divisor)?);
            // Exact multiples of π/4. Independent enclosures of the
            // two products in a complex multiplication can miss zero.
            if diagonal && k % 4 == 2 {
                power.0 = B::integer(0, w);
            }
            if diagonal && k % 4 == 0 {
                power.1 = B::integer(0, w);
            }
            if self.vanished & (1 << i) != 0 {
                continue;
            }
            if moment.lo <= Float::zero(1)
                && moment.hi >= Float::zero(1)
                && self.symbols != 0
                && let Some(v) = cancellation::moment(&self.terms, k, w, &mut self.symbols)?
            {
                if v.lo.is_zero() && v.hi.is_zero() {
                    self.vanished |= 1 << i;
                    continue;
                }
                // Intersect two enclosures of the same moment.
                debug_assert!(v.lo <= moment.hi && moment.lo <= v.hi);
                if v.lo > moment.lo {
                    moment.lo = v.lo;
                }
                if v.hi < moment.hi {
                    moment.hi = v.hi;
                }
            }
            delta.0 = delta.0.add(&power.0.mul(&moment)?);
            delta.1 = delta.1.add(&power.1.mul(&moment)?);
        }
        Ok(delta)
    }

    fn real(&self, delta: &B, p: u64, mode: RoundingMode) -> Result<Option<Float>> {
        // Round A + δ directly at both endpoints. Rounding A to working
        // precision first can hide a crossing when A is a wide integer
        // very close to a p-bit number or midpoint.
        let lo = self.constant.checked_add(&delta.lo, p, mode)?;
        let hi = self.constant.checked_add(&delta.hi, p, mode)?;
        Ok((lo == hi && lo.is_sign_negative() == hi.is_sign_negative()).then_some(lo))
    }

    fn at(&mut self, w: u64, p: u64, mode: RoundingMode) -> Result<Option<C>> {
        let mut degree =
            (p + 8).div_ceil(self.decay as u64) as usize + usize::from(!self.s.im.is_zero());
        while degree <= ORDER && degree * self.terms.len() <= MAX_PRODUCTS {
            let (x, y) = self.correction(degree, w)?;
            // Let r=|Re s|+|Im s|. For n≤2^20, ln n < 16. Bound
            // the terms after d by geometric series in 16r, using
            // |Im s^k| ≤ k |Im s| r^(k−1) and k/k! ≤ 1.
            let scale = 1 + self.size - degree as i64 * self.decay;
            let re_err = B::integer(1, w).hi.checked_ldexp(scale - self.decay)?;
            let im_err = self.s.im.abs().checked_ldexp(scale + 4)?;
            let re = self.real(&x.widen(&re_err), p, mode)?;
            let im = if self.s.im.is_zero() {
                Some(self.s.im.round(p, mode))
            } else {
                rounded(y.widen(&im_err), p, mode)
            };
            // If the widths from arithmetic already exceed the
            // unresolved tails, retry with more working bits.
            let more = (re.is_none() && re_err >= x.hi.sub(&x.lo, w, Up))
                || (im.is_none() && im_err >= y.hi.sub(&y.lo, w, Up));
            if let (Some(re), Some(im)) = (re, im) {
                return Ok(Some(C::new(re, im)));
            }
            if !more || degree == ORDER {
                break;
            }
            degree = (2 * degree).min(ORDER);
        }
        Ok(None)
    }
}

pub(super) fn evaluate(
    a: &[Int],
    s: &C,
    base: u64,
    p: u64,
    mode: RoundingMode,
) -> Result<Option<C>> {
    let radius = s.re.abs().add(&s.im.abs(), base, Up);
    if radius.is_zero() {
        return Ok(None);
    }
    let decay = -(radius.exponent().unwrap() + base as i64 + 4);
    if decay < 16 {
        return Ok(None);
    }
    let mut terms = Vec::new();
    let mut largest = 0;
    for (i, c) in a.iter().enumerate().skip(1) {
        if !c.is_zero() {
            terms.push((i + 1, c));
            largest = largest.max(c.bit_len());
        }
    }
    let first = a.first().unwrap_or(&Int::ZERO);
    if terms.is_empty() {
        return Ok(Some(C::new(
            Float::from_int(first, p, mode),
            if s.im.is_zero() {
                s.im.round(p, mode)
            } else {
                Float::zero(p)
            },
        )));
    }
    // Store the integer sum exactly, independent of the precision used
    // for the logarithmic moments. Zero needs just one bit.
    let constant = {
        let a = sum(&terms).add(first);
        let bits = u64::from(a.bit_len() - a.trailing_zeros()).max(1);
        Float::from_int(&a, bits, Nearest)
    };
    let mut expansion = Expansion {
        constant,
        size: i64::from(largest) + i64::from(terms.len().ilog2()) + 1,
        terms,
        s,
        decay,
        vanished: 0,
        symbols: SYMBOL_BUDGET,
    };
    for extra in [0, 64, 256, 1024, 4096] {
        let w = base + extra;
        if w > 8192 {
            break;
        }
        if let Some(value) = expansion.at(w, p, mode)? {
            return Ok(Some(value));
        }
    }
    Ok(None)
}
