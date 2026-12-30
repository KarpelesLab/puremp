//! Explicit enclosures for the public constants. All five functions
//! use the same endpoint agreement test as the elementary functions.

use super::*;
use crate::float::{CERTIFICATION_GUARD, catalan_scaled, iflt, merge_bm, split_bm, split_series};

macro_rules! constant_methods {
    ($ordinary:ident, $checked:ident, $limited:ident, $compute:ident, $par:literal, $doc:literal) => {
        #[doc = $doc]
        ///
        /// Panics if rounding cannot be certified with 65,536 extra bits
        /// or the working precision exceeds the implementation limit.
        pub fn $ordinary(precision: u64, mode: RoundingMode) -> Float {
            Self::$limited(
                precision,
                mode,
                precision.saturating_add(CERTIFICATION_GUARD),
            )
            .expect(concat!(stringify!($ordinary), " evaluation failed"))
        }

        checked_constant_methods!($checked, $limited, $compute, $par, $doc);
    };
}

macro_rules! checked_constant_methods {
    ($checked:ident, $limited:ident, $compute:ident, $par:literal, $doc:literal) => {
        #[doc = $doc]
        ///
        /// Returns [`Error::ResourceLimit`] if the default budget of
        /// 4096 extra bits does not suffice.
        pub fn $checked(precision: u64, mode: RoundingMode) -> Result<Float> {
            Self::$limited(precision, mode, precision.max(1).saturating_add(EXTRA_BITS))
        }

        #[doc = $doc]
        ///
        /// Returns [`Error::ResourceLimit`] if the rounding cannot be
        /// certified within `max_work_bits` fractional bits (at most
        /// 2³⁰ − 1). Exact integer products can be wider.
        pub fn $limited(precision: u64, mode: RoundingMode, max_work_bits: u64) -> Result<Float> {
            let p = precision.max(1);
            refine(p, max_work_bits.min(MAX_BITS), |w| {
                let (mid, radius) = $compute::<$par>(w)?;
                agree(mid, radius, -i128::from(w), p, mode)
            })
        }
    };
}

impl Float {
    constant_methods!(
        pi,
        checked_pi,
        checked_pi_with_limit,
        pi_bounds,
        false,
        "Returns π, correctly rounded."
    );
    #[cfg(feature = "parallel")]
    constant_methods!(
        pi_parallel,
        checked_pi_parallel,
        checked_pi_parallel_with_limit,
        pi_bounds,
        true,
        "Returns π, correctly rounded. Large series use parallel binary splitting."
    );
    checked_constant_methods!(
        checked_pi_chudnovsky,
        checked_pi_chudnovsky_with_limit,
        chudnovsky_bounds,
        false,
        "Returns π, correctly rounded using the Chudnovsky series without a table lookup."
    );
    #[cfg(feature = "parallel")]
    checked_constant_methods!(
        checked_pi_chudnovsky_parallel,
        checked_pi_chudnovsky_parallel_with_limit,
        chudnovsky_bounds,
        true,
        "Returns π, correctly rounded using parallel Chudnovsky binary splitting."
    );
    checked_constant_methods!(
        checked_pi_machin,
        checked_pi_machin_with_limit,
        machin_bounds,
        false,
        "Returns π, correctly rounded using Machin’s formula without a table lookup."
    );
    #[cfg(feature = "parallel")]
    checked_constant_methods!(
        checked_pi_machin_parallel,
        checked_pi_machin_parallel_with_limit,
        machin_bounds,
        true,
        "Returns π, correctly rounded using parallel Machin binary splitting."
    );
    constant_methods!(
        ln2,
        checked_ln2,
        checked_ln2_with_limit,
        ln2_bounds,
        false,
        "Returns ln 2, correctly rounded."
    );
    #[cfg(feature = "parallel")]
    constant_methods!(
        ln2_parallel,
        checked_ln2_parallel,
        checked_ln2_parallel_with_limit,
        ln2_bounds,
        true,
        "Returns ln 2, correctly rounded. Large series use parallel binary splitting."
    );
    constant_methods!(
        e,
        checked_e,
        checked_e_with_limit,
        e_bounds,
        false,
        "Returns Euler's number e, correctly rounded."
    );
    #[cfg(feature = "parallel")]
    constant_methods!(
        e_parallel,
        checked_e_parallel,
        checked_e_parallel_with_limit,
        e_bounds,
        true,
        "Returns Euler's number e, correctly rounded. Large series use parallel binary splitting."
    );
    constant_methods!(
        euler_gamma,
        checked_euler_gamma,
        checked_euler_gamma_with_limit,
        euler_bounds,
        false,
        "Returns the Euler–Mascheroni constant γ, correctly rounded."
    );
    #[cfg(feature = "parallel")]
    constant_methods!(
        euler_gamma_parallel,
        checked_euler_gamma_parallel,
        checked_euler_gamma_parallel_with_limit,
        euler_bounds,
        true,
        "Returns the Euler–Mascheroni constant γ, correctly rounded. Large series use parallel binary splitting."
    );
    constant_methods!(
        catalan,
        checked_catalan,
        checked_catalan_with_limit,
        catalan_bounds,
        false,
        "Returns Catalan's constant G, correctly rounded."
    );
    #[cfg(feature = "parallel")]
    constant_methods!(
        catalan_parallel,
        checked_catalan_parallel,
        checked_catalan_parallel_with_limit,
        catalan_bounds,
        true,
        "Returns Catalan's constant G, correctly rounded. Large series use parallel binary splitting."
    );
}

pub(super) fn pi_bounds<const PAR: bool>(w: u64) -> Result<(Int, Int)> {
    if w > CONST_BITS {
        return chudnovsky_bounds::<PAR>(w);
    }
    Ok((
        get_constant::<PAR>(true, w).mul_u64(2),
        Int::from_u64(2 * constant_error(true, w)),
    ))
}

fn chudnovsky_bounds<const PAR: bool>(w: u64) -> Result<(Int, Int)> {
    Ok((chudnovsky::scaled::<PAR>(w), Int::from(chudnovsky::RADIUS)))
}

fn machin_bounds<const PAR: bool>(w: u64) -> Result<(Int, Int)> {
    Ok((machin_half_pi::<PAR>(w).mul_u64(2), Int::from(40)))
}

fn ln2_bounds<const PAR: bool>(w: u64) -> Result<(Int, Int)> {
    Ok((
        get_constant::<PAR>(false, w),
        Int::from_u64(constant_error(false, w)),
    ))
}

// π and ln 2 already have tables. For the other constants, cache just
// the most recent modest enclosure for each series per thread, up to
// 8192 requested bits plus the initial 24 guard bits. Matching the exact
// working precision preserves every refinement decision, including
// explicit limits and changes of rounding mode. No lock is held during
// computation, and large requests never grow the cache.
#[cfg(feature = "std")]
enum Series {
    E,
    Catalan,
    Euler,
}

#[cfg(feature = "std")]
fn cached(
    series: Series,
    w: u64,
    compute: impl FnOnce(u64) -> Result<(Int, Int)>,
) -> Result<(Int, Int)> {
    use core::cell::RefCell;
    type Entry = Option<(u64, (Int, Int))>;
    std::thread_local! {
        static CACHE: RefCell<[Entry; 3]> = const { RefCell::new([None, None, None]) };
    }

    if w > 8192 + 24 {
        return compute(w);
    }
    let index = series as usize;
    // Thread-local storage can be unavailable during thread teardown.
    if let Ok(Some(bounds)) = CACHE.try_with(|cache| {
        cache.borrow()[index]
            .as_ref()
            .filter(|(bits, _)| *bits == w)
            .map(|(_, bounds)| bounds.clone())
    }) {
        return Ok(bounds);
    }
    let bounds = compute(w)?;
    let _ = CACHE.try_with(|cache| cache.borrow_mut()[index] = Some((w, bounds.clone())));
    Ok(bounds)
}

fn e_bounds<const PAR: bool>(w: u64) -> Result<(Int, Int)> {
    #[cfg(feature = "std")]
    return cached(Series::E, w, e_series::<PAR>);
    #[cfg(not(feature = "std"))]
    e_series::<PAR>(w)
}

fn e_series<const PAR: bool>(w: u64) -> Result<(Int, Int)> {
    // Sum 1/k! by exact binary splitting. After k!, the omitted tail
    // is below 2/(k+1)!, hence below 2^-w once k! exceeds 2^w.
    // ln(k!) > k(ln k−1) by integration. Since e < 2^1.5, choose
    // the least k with k·(floor(log₂ k)−1.5) > w.
    let (mut lo, mut k) = (3u64, 2 * w + 4);
    while k - lo > 1 {
        let mid = (k + lo) / 2;
        if mid * (2 * u64::from(mid.ilog2()) - 3) > 2 * w {
            k = mid;
        } else {
            lo = mid;
        }
    }
    let (q, t) = split_series::<PAR, _>(1, k + 1, 8192, split_factorial, merge_factorial);
    let m = t.shl(w).div_rem(&q).unwrap().0;
    Ok((Int::from(m).add(&Int::ONE.mul_2k(w)), Int::from(2)))
}

// Return Q=∏_{a≤j<b} j and T=Σ_{a≤k<b} ∏_{k<j<b} j.
// T ≤ 2Q by comparison with the factorial series, so a leaf
// with at most 126 product bits fits in two machine words.
fn split_factorial(a: u64, b: u64) -> (Nat, Nat) {
    if (b - a) * u64::from(b.ilog2() + 1) <= 126 {
        let (mut q, mut t) = (1u128, 0u128);
        for k in a..b {
            q *= u128::from(k);
            t = t * u128::from(k) + 1;
        }
        return (Nat::from_u128(q), Nat::from_u128(t));
    }
    let m = (a + b) / 2;
    merge_factorial(&split_factorial(a, m), &split_factorial(m, b))
}

fn merge_factorial((q1, t1): &(Nat, Nat), (q2, t2): &(Nat, Nat)) -> (Nat, Nat) {
    (q1.mul(q2), t1.mul(q2).add(t2))
}

fn catalan_bounds<const PAR: bool>(w: u64) -> Result<(Int, Int)> {
    #[cfg(feature = "std")]
    return cached(Series::Catalan, w, catalan_series::<PAR>);
    #[cfg(not(feature = "std"))]
    catalan_series::<PAR>(w)
}

fn catalan_series<const PAR: bool>(w: u64) -> Result<(Int, Int)> {
    // In the Pilehrood sum p(i)/q(i) < 1/128 for i>0, p(0)/q(0)<1
    // and c(i) < 1024(i+1)^2. Consecutive terms shrink by at least
    // 128/5. Thus the tail past k terms is < 32(k+1)^2 · 2^(-7k).
    let k = (w + 2 * u64::from(w.ilog2()) + 16).div_ceil(7);
    if k >= 1 << 24 {
        return Err(Error::ResourceLimit); // u128 polynomial leaf bounds
    }
    Ok((Int::from(catalan_scaled::<PAR>(w, k).shr(6)), Int::from(2)))
}

// Brent–McMillan B1. Write t_k=(N^k/k!)², A=Σ t_k H_k, B=Σ t_k.
// The Bessel series give A/B−ln N = γ + K₀(2N)/I₀(2N).
// Use cosh(t)≥1+t²/2 in K₀'s integral to get K₀ ≤ e^(-2N)√(π/(4N)).
// Integrating e^(2N cos t)/π just over [0,1/√N] gives
// I₀ ≥ e^(2N−1)/(π√N). Their ratio is below 8 e^(-4N).
//
// Bound t_{4N}/t_N by integrating ln(t/N) from N to 4N,
// obtaining exp(−2N(4ln 4−3)) < exp(−5N). Beyond 4N the
// ratio is ≤1/16. After m=4N+4 the error in A/B is below
// Σ_{k>m} k·16^(4N−k)·exp(−5N) < exp(−4N), since H_k ≤ k
// and the denominator includes t_N.
pub(super) fn euler_bounds<const PAR: bool>(w: u64) -> Result<(Int, Int)> {
    #[cfg(feature = "std")]
    return cached(Series::Euler, w, euler_series::<PAR>);
    #[cfg(not(feature = "std"))]
    euler_series::<PAR>(w)
}

fn euler_series<const PAR: bool>(w: u64) -> Result<(Int, Int)> {
    let n = ((w + 4) * 710).div_ceil(4096); // ln 2 < 710/1024
    let m = 4 * n + 4;
    let n2 = Nat::from_u64(n).square();
    let (_, d, t, _, v) =
        split_series::<PAR, _>(1, m + 1, 512, |a, b| split_bm(a, b, &n2), merge_bm);
    let denominator = d.mul(&d.square().add(&t));
    // A/B ≤ H_m ≤ 1+log₂(m). Truncating both numerator and
    // denominator by the same power of two leaves denominator ≥
    // 2^(w−1), costing at most 2(1+H_m) units in the quotient.
    let chop = denominator.bit_len().saturating_sub(w);
    let ratio = Int::from(
        v.shr(chop)
            .shl(w)
            .div_rem(&denominator.shr(chop))
            .unwrap()
            .0,
    );
    let (ln, radius) = logarithm(&iflt(n as i64, 32), w)?;
    Ok((ratio.sub(&ln), radius.add_u64(8 + 2 * u64::from(m.ilog2()))))
}

mod more;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::float::scaled_floor;

    #[cfg(feature = "std")]
    #[test]
    fn cache_keys_include_series_and_exact_work_precision() {
        for (slot, compute) in [
            (
                Series::E,
                e_series::<false> as fn(u64) -> Result<(Int, Int)>,
            ),
            (Series::Catalan, catalan_series::<false>),
            (Series::Euler, euler_series::<false>),
        ] {
            let expected = compute(153).unwrap();
            assert_eq!(cached(slot, 153, compute).unwrap(), expected);
        }
        assert_eq!(
            cached(Series::E, 153, |_| panic!()).unwrap(),
            e_series::<false>(153).unwrap()
        );
        assert_eq!(
            cached(Series::E, 152, |_| Err(Error::ResourceLimit)),
            Err(Error::ResourceLimit)
        );
        assert_eq!(
            cached(Series::E, 153, |_| panic!()).unwrap(),
            e_series::<false>(153).unwrap()
        );
        // Do not retain large entries.
        assert_eq!(
            cached(Series::E, 16384, e_series::<false>).unwrap(),
            e_series::<false>(16384).unwrap()
        );
        assert_eq!(
            cached(Series::E, 16384, |_| Err(Error::ResourceLimit)),
            Err(Error::ResourceLimit)
        );
    }

    #[test]
    fn scaled_quotient_matches_full_division_close_to_boundaries() {
        for bits in [1, 63, 64, 65, 255, 512] {
            for width in [64, 256, 4096] {
                let d = Nat::one().shl(width).add_u64(31);
                let a = d.mul(&Nat::from_u64(3));
                for num in [
                    a.checked_sub(&Nat::one()).unwrap(),
                    a.clone(),
                    a.add_u64(1),
                    a.shr(2).add(&a.shr(8)),
                    a.div_rem(&Nat::from_u64(7)).unwrap().0,
                ] {
                    assert_eq!(
                        scaled_floor(&num, &d, bits),
                        num.shl(bits).div_rem(&d).unwrap().0
                    );
                }
            }
        }
    }
}
