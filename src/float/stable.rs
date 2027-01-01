//! Elementary combinations evaluated without forming an overflowing or
//! nearly cancelling intermediate at the requested precision.
use super::{Float, RoundingMode, iflt};
use crate::{
    Error, Int, Result,
    special::bounds::{Bounds as B, certify},
};
use RoundingMode::{TowardNegative as Down, TowardPositive as Up};
use alloc::vec::Vec;
use core::borrow::Borrow;

// Retry the entire batch only if an output straddles a rounding
// breakpoint.
pub(super) fn refine_batch<T>(p: u64, mut f: impl FnMut(u64) -> Result<Option<T>>) -> Result<T> {
    for extra in [48, 96, 256, 1024, 4096] {
        let w = p.saturating_add(extra);
        if w > 1 << 24 {
            break;
        }
        if let Some(result) = f(w)? {
            return Ok(result);
        }
    }
    Err(Error::ResourceLimit)
}

// If a known strict bound lands exactly on a breakpoint, approach
// it from the interior. Do not weaken a directed result to nearest.
pub(super) fn round_interval(
    b: &B,
    p: u64,
    m: RoundingMode,
    open_low: bool,
    open_high: bool,
) -> Result<Option<Float>> {
    let lo = if open_low && !b.lo.is_zero() {
        b.lo.round_perturbed(false, p, m)?.0
    } else {
        b.lo.checked_round(p, m)?
    };
    let hi = if open_high && !b.hi.is_zero() {
        b.hi.round_perturbed(true, p, m)?.0
    } else {
        b.hi.checked_round(p, m)?
    };
    Ok((lo == hi && lo.is_sign_negative() == hi.is_sign_negative()).then_some(lo))
}

fn work(p: u64) -> Result<u64> {
    if p > (1 << 24) - 64 {
        Err(Error::ResourceLimit)
    } else {
        Ok(p.max(1) + 64)
    }
}

// For z < 0, ln(1-exp(z)) decreases with z. Use expm1 for
// nearly coincident inputs and log1p for well separated inputs.
fn log_complement(z: &Float, w: u64, mode: RoundingMode) -> Result<Float> {
    let reverse = if mode == Down { Up } else { Down };
    if z < &iflt(-1, 1) {
        z.checked_exp(w, reverse)?.neg().checked_log1p(w, mode)
    } else {
        z.checked_expm1(w, reverse)?.neg().checked_ln(w, mode)
    }
}

impl Float {
    /// Correctly rounded ln(1 − exp(x)) for finite x < 0. Uses expm1
    /// near zero and log1p in the negative tail.
    pub fn checked_log1mexp(&self, p: u64, m: RoundingMode) -> Result<Self> {
        if !self.is_finite() || self.is_zero() || !self.is_sign_negative() {
            return Err(Error::Domain);
        }
        let p = p.max(1);
        certify(work(p)?, p, m, |w| {
            Ok(Some(B::at(|mode| log_complement(self, w, mode))?))
        })
    }

    /// ln(1 − exp(x)). Returns −∞ at zero and NaN for positive inputs.
    pub fn log1mexp(&self, p: u64, m: RoundingMode) -> Self {
        if self.is_zero() {
            return Self::inf_signed(true, p);
        }
        if self.is_nan() || !self.is_sign_negative() {
            return Self::nan(p);
        }
        if self.is_infinite() {
            return Self::zero_signed(true, p);
        }
        self.checked_log1mexp(p, m)
            .expect("log1mexp evaluation failed")
    }

    /// Correctly rounded ln(exp(x) + exp(y)) for finite operands.
    pub fn checked_logaddexp(&self, y: &Self, p: u64, m: RoundingMode) -> Result<Self> {
        log_sum::<false>(&[self, y], p.max(1), m)
    }

    /// ln(exp(x) + exp(y)), with a shared scale for the exponentials.
    pub fn logaddexp(&self, y: &Self, p: u64, m: RoundingMode) -> Self {
        if self.is_nan() || y.is_nan() {
            return Self::nan(p);
        }
        if self.is_infinite() && self.is_sign_negative() {
            return y.round(p, m);
        }
        if y.is_infinite() && y.is_sign_negative() {
            return self.round(p, m);
        }
        if self.is_infinite() || y.is_infinite() {
            return Self::inf_signed(false, p);
        }
        self.checked_logaddexp(y, p, m)
            .expect("logaddexp evaluation failed")
    }

    /// Correctly rounded ln(exp(x) − exp(y)) for finite x > y.
    /// This remains usable when the original exponentials overflow
    /// or round to the same value. The result is rounded once.
    pub fn checked_logsubexp(&self, y: &Self, p: u64, m: RoundingMode) -> Result<Self> {
        if !self.is_finite() || !y.is_finite() || self <= y {
            return Err(Error::Domain);
        }
        let p = p.max(1);
        let base = work(p)?;
        if self.is_zero() {
            return y.checked_log1mexp(p, m);
        }
        // For a gap g >= 1 the strictly negative correction has
        // magnitude -ln(1-exp(-g)) < 2 exp(-g) < 2^(1-g).
        // A gap past this cutoff can only break a rounding tie.
        let top = i128::from(self.exponent().unwrap()) + i128::from(self.precision());
        let threshold = (i128::from(p.max(self.precision())) - top).max(0) + 8;
        let cutoff = Float::from_int(&Int::from(threshold), 128, Up);
        if (!self.is_sign_negative()
            && y.is_sign_negative()
            && (self >= &cutoff || y <= &cutoff.neg()))
            || self.checked_sub(y, 128, Down).is_ok_and(|g| g >= cutoff)
        {
            return self.round_perturbed(true, p, m).map(|r| r.0);
        }
        certify(base, p, m, |w| {
            let gap = B::at(|mode| y.checked_sub(self, w, mode))?;
            Ok(Some(B {
                lo: self.checked_add(&log_complement(&gap.hi, w, Down)?, w, Down)?,
                hi: self.checked_add(&log_complement(&gap.lo, w, Up)?, w, Up)?,
            }))
        })
    }

    /// ln(exp(x) − exp(y)). Equal finite inputs give −∞.
    /// A negative difference or ∞ minus ∞ gives NaN.
    pub fn logsubexp(&self, y: &Self, p: u64, m: RoundingMode) -> Self {
        if self.is_nan() || y.is_nan() || self < y || (y.is_infinite() && !y.is_sign_negative()) {
            return Self::nan(p);
        }
        if self == y {
            return Self::inf_signed(true, p);
        }
        if self.is_infinite() || y.is_infinite() {
            return self.round(p, m);
        }
        self.checked_logsubexp(y, p, m)
            .expect("logsubexp evaluation failed")
    }

    /// Correctly rounded natural logarithm of a sum of exponentials.
    /// The slice must be nonempty and finite. One maximum term is kept
    /// separate so the other terms are summed before calling log1p.
    pub fn checked_logsumexp(xs: &[Self], p: u64, m: RoundingMode) -> Result<Self> {
        log_sum::<false>(xs, p.max(1), m)
    }

    /// Evaluate the exponentials of [`Self::checked_logsumexp`] in parallel.
    /// Directed bounds and the final rounding are independent of worker count.
    #[cfg(feature = "parallel")]
    pub fn checked_logsumexp_parallel(xs: &[Self], p: u64, m: RoundingMode) -> Result<Self> {
        log_sum::<true>(xs, p.max(1), m)
    }

    /// Parallel [`Self::logsumexp`], including empty and nonfinite inputs.
    #[cfg(feature = "parallel")]
    pub fn logsumexp_parallel(xs: &[Self], p: u64, m: RoundingMode) -> Self {
        if xs.is_empty() || xs.iter().any(|x| !x.is_finite()) {
            return Self::logsumexp(xs, p, m);
        }
        Self::checked_logsumexp_parallel(xs, p, m).expect("logsumexp evaluation failed")
    }

    /// Natural logarithm of a sum of exponentials. An empty sum gives −∞.
    pub fn logsumexp(xs: &[Self], p: u64, m: RoundingMode) -> Self {
        if xs.iter().any(Self::is_nan) {
            return Self::nan(p);
        }
        if xs.iter().any(|x| x.is_infinite() && !x.is_sign_negative()) {
            return Self::inf_signed(false, p);
        }
        let finite: Vec<_> = xs.iter().filter(|x| x.is_finite()).collect();
        if finite.is_empty() {
            return Self::inf_signed(true, p);
        }
        log_sum::<false>(&finite, p.max(1), m).expect("logsumexp evaluation failed")
    }

    /// Correctly rounded scaled complementary error function exp(x²) erfc(x).
    /// A positive tail uses the alternating expansion with first-omitted-term
    /// bounds. Returns an error for nonfinite x, exponent overflow or if the
    /// requested rounding is unresolved within the working precision limit.
    pub fn checked_erfcx(&self, p: u64, m: RoundingMode) -> Result<Self> {
        if !self.is_finite() {
            return Err(Error::Domain);
        }
        let p = p.max(1);
        if self.is_zero() {
            return Ok(iflt(1, p));
        }
        let base = work(p)?;
        let top = i128::from(self.exponent().unwrap()) + i128::from(self.precision()) - 1;
        if top < -i128::from(p) - 4 {
            // On |x| < 1/32, 0 < erfcx(x) < 3, so its derivative
            // 2x erfcx(x) − 2/√π is strictly between −2 and 0.
            // The result is within 2^(-p-3) of one, on a known side.
            // Avoid squaring x, which may be below the exponent range.
            return iflt(1, 1)
                .round_perturbed(!self.is_sign_negative(), p, m)
                .map(|r| r.0);
        }
        certify(base, p, m, |w| {
            if !self.is_sign_negative() && top >= 0 && (top >= 32 || (1u64 << (2 * top)) >= 4 * w) {
                return Ok(Some(erfcx_tail(self, top, w)?));
            }
            let square = B::at(|d| self.checked_mul(self, w, d))?;
            let factor = B::at(|d| self.checked_erfc(w, d))?;
            Ok(Some(factor.mul(&square.exp()?)?))
        })
    }

    /// Scaled complementary error function, tending to zero as x → +∞.
    pub fn erfcx(&self, p: u64, m: RoundingMode) -> Self {
        if self.is_nan() {
            return Self::nan(p);
        }
        if self.is_infinite() {
            return if self.is_sign_negative() {
                Self::inf_signed(false, p)
            } else {
                Self::zero(p)
            };
        }
        self.checked_erfcx(p, m).expect("erfcx evaluation failed")
    }
}

// For x ≤ pivot, enclose exp(x−pivot). When the difference is
// exactly representable, one downward exponential and its successor
// enclose the value. Equal logits have the exact weight one.
pub(super) fn shifted_exp(x: &Float, pivot: &Float, w: u64) -> Result<B> {
    if x == pivot {
        return Ok(B::integer(1, w));
    }
    let shift = B::at(|m| x.checked_sub(pivot, w, m))?;
    if shift.lo == shift.hi {
        let lo = shift.lo.checked_exp(w, Down)?;
        let hi = lo.next_up();
        Ok(B { lo, hi })
    } else {
        shift.exp()
    }
}

// Compress low-cardinality logits before the first exponential. A
// small sorted table suffices even when equal inputs are interleaved.
// Give up early for mostly distinct inputs and stream the original
// slice instead. Omit a single pivot or target when requested.
pub(super) fn repeated_terms(
    xs: &[impl Borrow<Float>],
    skip: Option<usize>,
) -> Option<Vec<(&Float, usize)>> {
    let n = xs.len() - usize::from(skip.is_some());
    let skip = skip.unwrap_or(xs.len());
    if n < 16 {
        return None;
    }
    let mut groups = Vec::<(&Float, usize)>::new();
    let mut i = 0;
    let get = |i: usize| xs[i + usize::from(i >= skip)].borrow();
    while i < n {
        let a = get(i);
        let start = i;
        i += 1;
        while i < n && get(i) == a {
            i += 1
        }
        match groups.binary_search_by(|(b, _)| (*b).partial_cmp(a).unwrap()) {
            Ok(k) => groups[k].1 += i - start,
            Err(k) => {
                if groups.len() == 256 || (groups.len() >= (n / 8).max(8) && i < 2 * groups.len()) {
                    return None;
                }
                groups.insert(k, (a, i - start));
            }
        }
    }
    (2 * groups.len() <= n).then_some(groups)
}

pub(crate) fn log_sum<const PARALLEL: bool>(
    xs: &[impl Borrow<Float> + Sync],
    p: u64,
    m: RoundingMode,
) -> Result<Float> {
    if xs.is_empty() || xs.iter().any(|x| !x.borrow().is_finite()) {
        return Err(Error::Domain);
    }
    if xs.len() == 1 {
        return xs[0].borrow().checked_round(p, m);
    }
    let mut index = 0;
    for i in 1..xs.len() {
        if xs[i].borrow() > xs[index].borrow() {
            index = i;
        }
    }
    let pivot = xs[index].borrow();
    // If every positive correction together is strictly smaller than
    // the distance between grid points, only an exact tie can change.
    if !pivot.is_zero() {
        let top = i128::from(pivot.exponent().unwrap()) + i128::from(pivot.precision());
        // The correction is at most ln(xs.len()) < 64. This also
        // covers coincident maxima with very large exponents.
        if top > i128::from(p.max(pivot.precision())) + 10 {
            return pivot.round_perturbed(false, p, m).map(|r| r.0);
        }
        let cutoff = (i128::from(p.max(pivot.precision())) - top).max(0) + 70;
        let cutoff = Float::from_int(&Int::from(cutoff), 128, Up);
        if xs.iter().enumerate().all(|(i, x)| {
            i == index
                || pivot
                    .checked_sub(x.borrow(), 128, Down)
                    .is_ok_and(|gap| gap >= cutoff)
        }) {
            return pivot.round_perturbed(false, p, m).map(|r| r.0);
        }
    }
    let grouped = repeated_terms(xs, Some(index));
    certify(work(p)?, p, m, |w| {
        let count = grouped.as_ref().map_or(xs.len() - 1, Vec::len);
        let accumulate = |range: core::ops::Range<usize>| -> Result<_> {
            let mut sum = super::reduce::BoundsSum::default();
            if let Some(groups) = &grouped {
                for &(x, n) in &groups[range] {
                    sum.push_scaled(&shifted_exp(x, pivot, w)?, &Int::from(n))?;
                }
            } else {
                for i in range {
                    let x = xs[i + usize::from(i >= index)].borrow();
                    sum.push(&shifted_exp(x, pivot, w)?)?;
                }
            }
            Ok(sum)
        };
        #[cfg(feature = "parallel")]
        let sum = if PARALLEL && crate::parallel::workers(count, 16) > 1 {
            let mut sum = super::reduce::BoundsSum::default();
            for part in crate::parallel::chunks(count, 16, accumulate) {
                sum.merge(part?);
            }
            sum
        } else {
            accumulate(0..count)?
        };
        #[cfg(not(feature = "parallel"))]
        let sum = accumulate(0..count)?;
        let terms = sum.finish(w)?;
        Ok(Some(B {
            lo: pivot.checked_add(&terms.lo.checked_log1p(w, Down)?, w, Down)?,
            hi: pivot.checked_add(&terms.hi.checked_log1p(w, Up)?, w, Up)?,
        }))
    })
}

// Repeated integration by parts in the Gaussian tail gives alternating
// terms with ratio (2k−1)/(2x²). The integral remainder has the next
// term's sign and is bounded by its magnitude.
fn erfcx_tail(x: &Float, top: i128, w: u64) -> Result<B> {
    let one = B::integer(1, w);
    let reciprocal = B::at(|d| one.lo.checked_div(x, w, d))?;
    let factor = reciprocal.div(&B::at(|d| Float::checked_pi(w, d)?.checked_sqrt(w, d))?)?;
    let eps = Float::from_int_exp(&Int::ONE, -(w as i64) + 4, w, Up);
    if top >= i128::from(w) {
        return factor.mul(&one.widen(&eps));
    }
    let ratio = reciprocal.mul(&reciprocal)?.div(&B::integer(2, w))?;
    let mut sum = one.clone();
    let mut term = one;
    for k in 1..=w {
        term = term.mul(&ratio)?.mul(&B::integer(2 * k - 1, w))?;
        if term.hi <= eps {
            return factor.mul(&sum.widen(&term.hi));
        }
        sum = if k % 2 == 1 {
            sum.sub(&term)
        } else {
            sum.add(&term)
        };
    }
    Err(Error::ResourceLimit)
}
