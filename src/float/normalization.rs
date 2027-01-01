//! Exact dyadic reductions for normalization and its derivatives.
use super::{Float, RoundingMode};
use crate::{Error, Int, Result};
use RoundingMode::{Nearest, TowardNegative as Down, TowardPositive as Up};
use alloc::vec::Vec;

pub(super) const MAX_BITS: i128 = 1 << 20;

pub(super) fn precision(p: u64) -> Result<u64> {
    if p > 1 << 24 {
        return Err(Error::ResourceLimit);
    }
    Ok(p.max(1))
}

// Find the smallest occupied bit, ignoring trailing zeros and zero
// entries. Exponents of the common scale itself need not fit in i64.
pub(super) fn scale(xs: &[Float], mut low: Option<i128>) -> Result<i128> {
    if xs.is_empty() {
        return Err(Error::Domain);
    }
    for x in xs {
        if !x.is_finite() {
            return Err(Error::Domain);
        }
        if let Some(e) = bottom(x) {
            low = Some(low.map_or(e, |v| v.min(e)));
        }
    }
    Ok(low.unwrap_or(0))
}

fn bottom(x: &Float) -> Option<i128> {
    Some(i128::from(x.exponent()?) + i128::from(x.significand()?.trailing_zeros()))
}

fn integer(x: &Float, e: i128) -> Result<Int> {
    let Some(sig) = x.significand() else {
        return Ok(Int::ZERO);
    };
    let shift = i128::from(x.exponent().unwrap()) - e;
    if i128::from(x.precision()) + shift > MAX_BITS {
        return Err(Error::ResourceLimit);
    }
    let mag = if shift < 0 {
        debug_assert!(-shift <= i128::from(sig.trailing_zeros()));
        sig.shr((-shift) as u64)
    } else {
        sig.shl(shift as u64)
    };
    Ok(Int::from_sign_magnitude(x.sign(), mag))
}

pub(super) fn align(xs: &[Float], e: i128) -> Result<Vec<Int>> {
    let mut bits = 0u64;
    xs.iter()
        .map(|x| {
            let a = integer(x, e)?;
            bits += u64::from(a.bit_len());
            if bits > 1 << 29 {
                return Err(Error::ResourceLimit);
            }
            Ok(a)
        })
        .collect()
}

pub(super) fn dot(a: &[Int], b: &[Int]) -> Int {
    // Small aligned entries often have products wider than one
    // limb. Stay in a signed double word until the sum outgrows it.
    let mut partial = 0i128;
    for (i, (x, y)) in a.iter().zip(b).enumerate() {
        if let (Some(r), Some(t)) = (x.to_i64(), y.to_i64())
            && let Some(sum) = partial.checked_add(i128::from(r) * i128::from(t))
        {
            partial = sum;
        } else {
            let mut s = Int::from_i128(partial);
            for (x, y) in a[i..].iter().zip(&b[i..]) {
                s.addmul(x, y);
            }
            return s;
        }
    }
    Int::from_i128(partial)
}

fn total(a: &[Int]) -> Int {
    a.iter().fold(Int::ZERO, |mut s, x| {
        s += x;
        s
    })
}

pub(super) fn exact(x: &Int) -> Float {
    Float::from_int(x, u64::from(x.bit_len()).max(1), Nearest)
}

// Compute x·2^shift / sqrt(d) by taking one square root of an exact
// quotient. Reversing the directed modes handles a negative numerator.
pub(super) fn ratio(x: &Int, d: &Float, shift: i128, p: u64, m: RoundingMode) -> Result<Float> {
    if x.is_zero() {
        return Ok(Float::zero(p));
    }
    let mode = match (x.is_negative(), m) {
        (true, Down) => Up,
        (true, Up) => Down,
        _ => m,
    };
    let y = exact(&x.square())
        .checked_sqrt_ratio(d, p, mode)?
        .checked_ldexp(shift)?;
    Ok(if x.is_negative() { y.neg() } else { y })
}

#[derive(Clone, Copy)]
enum Kind {
    Layer,
    Rms,
    Unit,
}

fn normalize(
    xs: &[Float],
    v: Option<&[Float]>,
    epsilon: &Float,
    kind: Kind,
    p: u64,
    m: RoundingMode,
) -> Result<Vec<Float>> {
    let p = precision(p)?;
    if !epsilon.is_finite() || epsilon < &Float::zero(1) || v.is_some_and(|v| v.len() != xs.len()) {
        return Err(Error::Domain);
    }
    let e = scale(xs, bottom(epsilon).map(|x| x.div_euclid(2)))?;
    let a = align(xs, e)?;
    let eps = integer(epsilon, 2 * e)?;
    let n = if matches!(kind, Kind::Unit) {
        1
    } else {
        xs.len() as u64
    };
    let center = matches!(kind, Kind::Layer);
    let s = if center { total(&a) } else { Int::ZERO };
    // x_i = a_i 2^e. With T_i = n a_i − s, the result is T_i / √D.
    // Centering is exact even when the mean rounds to an input value.
    let d = dot(&a, &a).add(&eps.mul_u64(n)).mul_u64(n).sub(&s.square());
    if d.is_zero() {
        return Err(Error::Domain);
    }
    if let Some(v) = v {
        let f = scale(v, None)?;
        let b = align(v, f)?;
        let t = if center { total(&b) } else { Int::ZERO };
        let c = dot(&a, &b).mul_u64(n).sub(&s.mul(&t));
        let cube = exact(&d.square().mul(&d));
        // U_i = n b_i − t. The directional derivative has numerator
        // U_i D − T_i C and denominator D^(3/2), with scale 2^(f−e).
        a.iter()
            .zip(&b)
            .map(|(x, y)| {
                let mut top = y.mul_u64(n).sub(&t).mul(&d);
                top.submul(&x.mul_u64(n).sub(&s), &c);
                ratio(&top, &cube, f - e, p, m)
            })
            .collect()
    } else {
        let denominator = exact(&d);
        a.iter()
            .map(|x| ratio(&x.mul_u64(n).sub(&s), &denominator, 0, p, m))
            .collect()
    }
}

struct Pair {
    a: Vec<Int>,
    b: Vec<Int>,
    e: i128,
    f: i128,
    aa: Int,
    bb: Int,
    ab: Int,
    denominator: Int,
}

impl Pair {
    fn new(xs: &[Float], ys: &[Float]) -> Result<Self> {
        if xs.len() != ys.len() {
            return Err(Error::Domain);
        }
        let e = scale(xs, None)?;
        let f = scale(ys, None)?;
        let a = align(xs, e)?;
        let b = align(ys, f)?;
        let aa = dot(&a, &a);
        let bb = dot(&b, &b);
        if aa.is_zero() || bb.is_zero() {
            return Err(Error::Domain);
        }
        let ab = dot(&a, &b);
        let denominator = aa.mul(&bb);
        Ok(Self {
            a,
            b,
            e,
            f,
            aa,
            bb,
            ab,
            denominator,
        })
    }

    fn value(&self, p: u64, m: RoundingMode) -> Result<Float> {
        ratio(&self.ab, &exact(&self.denominator), 0, p, m)
    }

    fn gradient(&self, first: bool, p: u64, m: RoundingMode) -> Result<Vec<Float>> {
        let (a, b, aa, e) = if first {
            (&self.a, &self.b, &self.aa, self.e)
        } else {
            (&self.b, &self.a, &self.bb, self.f)
        };
        let d = exact(&self.denominator.mul(&aa.square()));
        a.iter()
            .zip(b)
            .map(|(x, y)| {
                let mut num = aa.mul(y);
                num.submul(&self.ab, x);
                ratio(&num, &d, -e, p, m)
            })
            .collect()
    }
}

impl Float {
    /// Correctly rounded cosine similarity x·y / (‖x‖₂ ‖y‖₂). The
    /// vectors must have equal length, be finite and have nonzero
    /// norms. The dot products and squares are exact. See
    /// [`Self::checked_layer_norm`] for alignment limits.
    pub fn checked_cosine_similarity(
        xs: &[Self],
        ys: &[Self],
        p: u64,
        m: RoundingMode,
    ) -> Result<Self> {
        let p = precision(p)?;
        Pair::new(xs, ys)?.value(p, m)
    }

    /// Cosine similarity and its gradients with respect to the first and
    /// second inputs, respectively. All components are rounded independently.
    pub fn checked_cosine_similarity_with_gradients(
        xs: &[Self],
        ys: &[Self],
        p: u64,
        m: RoundingMode,
    ) -> Result<(Self, Vec<Self>, Vec<Self>)> {
        let p = precision(p)?;
        let pair = Pair::new(xs, ys)?;
        Ok((
            pair.value(p, m)?,
            pair.gradient(true, p, m)?,
            pair.gradient(false, p, m)?,
        ))
    }

    /// Normalize a finite nonzero vector to unit Euclidean length.
    /// Uses exact sums of squares and rounds each component once.
    pub fn checked_l2_normalize(xs: &[Self], p: u64, m: RoundingMode) -> Result<Vec<Self>> {
        normalize(xs, None, &Self::zero(1), Kind::Unit, p, m)
    }

    /// Jacobian-vector product of [`Self::checked_l2_normalize`].
    pub fn checked_l2_normalize_jvp(
        xs: &[Self],
        v: &[Self],
        p: u64,
        m: RoundingMode,
    ) -> Result<Vec<Self>> {
        normalize(xs, Some(v), &Self::zero(1), Kind::Unit, p, m)
    }

    /// Layer normalization without a learned affine transform. Subtract
    /// the mean, then divide by √(population variance + ε). Each result
    /// is correctly rounded from exact dyadic reductions.
    ///
    /// Requires a nonempty finite vector, finite ε ≥ 0 and a positive
    /// denominator. Normalization and cosine methods allow 2²⁴ output
    /// bits, at most 2²⁰ bits per aligned integer and 2²⁹ aligned bits
    /// in total per vector. Each vector has its own binary scale. The
    /// scale for x also accommodates ε at twice the scale exponent.
    ///
    /// ```
    /// use puremp::{Float, RoundingMode::Nearest};
    /// let x = [1., 3.].map(|t| Float::from_f64(t, 53, Nearest));
    /// let y = Float::checked_layer_norm(&x, &Float::zero(1), 80, Nearest)?;
    /// assert_eq!(y[0], Float::from_f64(-1., 80, Nearest));
    /// # Ok::<(), puremp::Error>(())
    /// ```
    pub fn checked_layer_norm(
        xs: &[Self],
        epsilon: &Self,
        p: u64,
        m: RoundingMode,
    ) -> Result<Vec<Self>> {
        normalize(xs, None, epsilon, Kind::Layer, p, m)
    }

    /// LayerNorm Jacobian applied to v. The Jacobian is symmetric, so
    /// this also gives the reverse-mode gradient before any affine step.
    pub fn checked_layer_norm_jvp(
        xs: &[Self],
        v: &[Self],
        epsilon: &Self,
        p: u64,
        m: RoundingMode,
    ) -> Result<Vec<Self>> {
        normalize(xs, Some(v), epsilon, Kind::Layer, p, m)
    }

    /// Root mean square normalization xᵢ / √(mean(x²) + ε), without
    /// learned gains. See [`Self::checked_layer_norm`] for limits.
    pub fn checked_rms_norm(
        xs: &[Self],
        epsilon: &Self,
        p: u64,
        m: RoundingMode,
    ) -> Result<Vec<Self>> {
        normalize(xs, None, epsilon, Kind::Rms, p, m)
    }

    /// RMSNorm Jacobian applied to v, also its reverse-mode gradient.
    pub fn checked_rms_norm_jvp(
        xs: &[Self],
        v: &[Self],
        epsilon: &Self,
        p: u64,
        m: RoundingMode,
    ) -> Result<Vec<Self>> {
        normalize(xs, Some(v), epsilon, Kind::Rms, p, m)
    }
}
