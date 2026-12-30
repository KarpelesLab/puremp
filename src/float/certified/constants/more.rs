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
