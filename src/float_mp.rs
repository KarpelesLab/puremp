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

/// Reconstruct the smooth rational factor N/D contributed by the odd
/// primes, and ln(N/D) at scale 2^w. Each prime logarithm costs at
/// most two scaled units per copy including truncation, so the error
/// is bounded by twice the returned weight.
pub(crate) fn odd_factors(powers: &[i64; 12], w: u64) -> Option<(Nat, Nat, Int, u64)> {
    let weight: u64 = powers[1..].iter().map(|v| v.unsigned_abs()).sum();
    if weight > 512 {
        return None;
    }
    let mut numerator = Nat::one();
    let mut denominator = Nat::one();
    let mut mid = Int::ZERO;
    let shift = c::PLOG_BITS - w;
    // The truncated logs have equal storage requirements. Keep one
    // extra limb for the product with the (small) exponent.
    let mut words = alloc::vec::Vec::with_capacity((w / 64) as usize + 2);
    for ((&power, &prime), sig) in powers[1..].iter().zip(&PRIMES[1..]).zip(SIGS) {
        if power == 0 {
            continue;
        }
        let factor = if power < 0 {
            &mut denominator
        } else {
            &mut numerator
        };
        for _ in 0..power.unsigned_abs() {
            factor.mul_assign_u64(prime);
        }
        words.clear();
        words.extend_from_slice(&sig[(shift / 64) as usize..]);
        let mut log = Nat::from_limb_vec(words);
        log.shr_assign_bits(shift % 64);
        log.mul_assign_u64(power.unsigned_abs());
        let log = Int::from(log);
        if power < 0 {
            mid -= &log;
        } else {
            mid += &log;
        }
        words = log.into_magnitude().into_limbs();
    }
    Some((numerator, denominator, mid, weight))
}

/// exp(r) = 2^power · (numerator / denominator) · exp(residual ± error)
/// with r, residual and error in units of 2^-w.
pub(crate) fn reduce(r: &Int, ln2: &Int, w: u64) -> Option<Reduction> {
    let e = exponents(r, w)?;

    let (numerator, denominator, log, weight) = odd_factors(&e, w)?;
    let error = 2 * (weight + e[0].unsigned_abs());
    let mut residual = r.sub(&log);
    if e[0] != 0 {
        residual.submul(&Int::from_i64(e[0]), ln2);
    }
    // Fall back when no appreciable reduction was achieved.
    if residual.bit_len() as u64 + 24 > w {
        return None;
    }
    Some(Reduction {
        residual,
        error,
        numerator: Int::from(numerator),
        denominator: Int::from(denominator),
        power: e[0],
    })
}

/// Round an `f64` to the nearest integer without `libm` (bare `no_std` has no
/// `f64::round`): `(x ± 0.5) as i64` truncates toward zero.
#[inline]
fn round_f64(x: f64) -> f64 {
    (x + if x >= 0.0 { 0.5 } else { -0.5 }) as i64 as f64
}

// Orthogonalize the fixed basis once at compile time. The resulting
// vectors only guide the nearest-plane search. All error bounds are
// still derived from the exact integer coefficients and the log tables.
const fn dot(a: &[f64; 13], b: &[f64; 13]) -> f64 {
    let mut s = 0.0;
    let mut i = 0;
    while i < 13 {
        s += a[i] * b[i];
        i += 1;
    }
    s
}

struct Basis {
    rows: [[f64; 13]; 12],
    orthogonal: [[f64; 13]; 12],
    norms: [f64; 12],
}

static BASIS: Basis = {
    let mut b = Basis {
        rows: [[0.0; 13]; 12],
        orthogonal: [[0.0; 13]; 12],
        norms: [0.0; 12],
    };
    let mut i = 0;
    while i < 12 {
        let mut t = 0;
        while t < 13 {
            b.rows[i][t] = c::MP_BASIS[i][t] as f64;
            t += 1;
        }
        b.orthogonal[i] = b.rows[i];
        let mut j = 0;
        while j < i {
            let mu = dot(&b.rows[i], &b.orthogonal[j]) / b.norms[j];
            let mut t = 0;
            while t < 13 {
                b.orthogonal[i][t] -= mu * b.orthogonal[j][t];
                t += 1;
            }
            j += 1;
        }
        b.norms[i] = dot(&b.orthogonal[i], &b.orthogonal[i]);
        i += 1;
    }
    b
};

fn babai_f64(r_scaled: &Int) -> Option<[i64; 12]> {
    let mut bv = [0.0; 13];
    bv[12] = r_scaled.to_i64()? as f64;
    let mut coeffs = [0i64; 12];
    for i in (0..12).rev() {
        let ci = round_f64(dot(&bv, &BASIS.orthogonal[i]) / BASIS.norms[i]);
        for (v, x) in bv.iter_mut().zip(BASIS.rows[i]) {
            *v -= ci * x;
        }
        coeffs[i] = ci as i64;
    }
    Some(coeffs)
}
