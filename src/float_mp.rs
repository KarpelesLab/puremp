//! Optional multi-prime argument reduction for certified exponentials and logarithms.
//!
//! The f64 nearest-plane calculation only suggests a vector of integer
//! exponents. Reconstruct the residual in fixed-point arithmetic with an
//! explicit uncertainty for every prime logarithm. A poor suggestion can
//! affect speed, never the rounding decision.
//!
//! Reference: F. Johansson, *Computing elementary functions using
//! multi-prime argument reduction* (2022).

use crate::float_mp_consts as c;
use crate::{Int, Nat};

pub(crate) const PRIMES: [u64; 12] = [2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37];
pub(crate) const SIGS: [&[u64]; 11] = [
    &c::LN_3,
    &c::LN_5,
    &c::LN_7,
    &c::LN_11,
    &c::LN_13,
    &c::LN_17,
    &c::LN_19,
    &c::LN_23,
    &c::LN_29,
    &c::LN_31,
    &c::LN_37,
];

pub(crate) struct Reduction {
    pub residual: Int,
    pub error: u64,
    pub numerator: Int,
    pub denominator: Int,
    pub power: i64,
}

/// Suggest integer exponents for the prime logs nearest r·2^-w.
/// Callers independently bound the error of the resulting reduction.
pub(crate) fn exponents(r: &Int, w: u64) -> Option<[i64; 12]> {
    if !(384..=c::PLOG_BITS).contains(&w) {
        return None;
    }
    let cf = babai_f64(&r.div_2k_trunc(w - c::MP_SCALE))?;
    let mut e = [0i64; 12];
    for (i, &ci) in cf.iter().enumerate() {
        for (j, ej) in e.iter_mut().enumerate() {
            *ej = ej.checked_add(ci.checked_mul(c::MP_BASIS[i][j])?)?;
        }
    }
    if e.iter().any(|&v| v.unsigned_abs() > w) {
        return None;
    }
    Some(e)
}

/// exp(r) = 2^power · (numerator / denominator) · exp(residual ± error)
/// with r, residual and error in units of 2^-w.
pub(crate) fn reduce(r: &Int, ln2: &Int, w: u64) -> Option<Reduction> {
    let e = exponents(r, w)?;

    // A table is within one unit at full precision (certified by test).
    // Truncation to w fractional bits costs at most one additional unit.
    let mut error = 0;
    let mut residual = r.clone();
    let shift = c::PLOG_BITS - w;
    for (j, &ej) in e.iter().enumerate() {
        if ej == 0 {
            continue;
        }
        let log = if j == 0 {
            ln2.clone()
        } else {
            Int::from(Nat::from_limbs(&SIGS[j - 1][(shift / 64) as usize..]).shr(shift % 64))
        };
        error += 2 * ej.unsigned_abs();
        residual.addmul(&Int::from_i64(-ej), &log);
    }
    // Fall back when no appreciable reduction was achieved.
    if residual.bit_len() as u64 + 24 > w {
        return None;
    }
    let (mut numerator, mut denominator) = (Int::ONE, Int::ONE);
    for (j, &ej) in e.iter().enumerate().skip(1) {
        if ej > 0 {
            numerator = numerator.mul(&Int::from_u64(PRIMES[j]).pow(ej as u64));
        } else if ej < 0 {
            denominator = denominator.mul(&Int::from_u64(PRIMES[j]).pow((-ej) as u64));
        }
    }
    Some(Reduction {
        residual,
        error,
        numerator,
        denominator,
        power: e[0],
    })
}

/// Round an `f64` to the nearest integer without `libm` (bare `no_std` has no
/// `f64::round`): `(x ± 0.5) as i64` truncates toward zero.
#[inline]
fn round_f64(x: f64) -> f64 {
    (x + if x >= 0.0 { 0.5 } else { -0.5 }) as i64 as f64
}

/// f64 Gram–Schmidt of the (constant) reduced basis, then Babai nearest-plane for
/// the target `(0,…,0, r_scaled)`. Returns the integer coefficients, or `None` if
/// `r_scaled` is too large for f64 to place accurately.
#[allow(clippy::needless_range_loop)] // the index drives bstar[i][t] / b[j][t] / bv[t] together
fn babai_f64(r_scaled: &Int) -> Option<[i64; 12]> {
    let dim = 13;
    let rt = r_scaled.to_i64()? as f64; // r is small; must fit f64 exactly-ish
    let b: [[f64; 13]; 12] =
        core::array::from_fn(|i| core::array::from_fn(|j| c::MP_BASIS[i][j] as f64));
    // Gram–Schmidt.
    let mut bstar = b;
    let dotf = |a: &[f64; 13], c: &[f64; 13]| a.iter().zip(c).map(|(x, y)| x * y).sum::<f64>();
    for i in 0..12 {
        for j in 0..i {
            let mu = dotf(&b[i], &bstar[j]) / dotf(&bstar[j], &bstar[j]);
            for t in 0..dim {
                bstar[i][t] -= mu * bstar[j][t];
            }
        }
    }
    let norm2: [f64; 12] = core::array::from_fn(|i| dotf(&bstar[i], &bstar[i]));
    // Nearest-plane on target = [0,…,0, rt].
    let mut bv = [0.0f64; 13];
    bv[12] = rt;
    let mut coeffs = [0i64; 12];
    for i in (0..12).rev() {
        let ci = round_f64(dotf(&bv, &bstar[i]) / norm2[i]);
        for t in 0..dim {
            bv[t] -= ci * b[i][t];
        }
        coeffs[i] = ci as i64;
    }
    Some(coeffs)
}
