//! Exact raw sums when the exponent spread is modest. Computing centered
//! products from rounded raw sums would lose the low bits of shifted samples.
//! Very wide samples use the compensated two-pass calculation instead.
use super::*;

// Measured in units of the smallest input exponent, each value is an
// integer of at most span bits. Add enough bits for the sample count.
// Separate columns may use different scales, even millions of bits apart.
fn width(xs: &[Float]) -> Option<u64> {
    let mut low = i64::MAX;
    let mut high = i64::MIN;
    for x in xs {
        if let Some(e) = x.exponent() {
            // Ignore precision padding. A column of high-precision
            // integers may span very few occupied bit positions.
            if e < low {
                low = if x.precision() <= 128 {
                    e
                } else {
                    low.min(e + x.significand().unwrap().trailing_zeros() as i64)
                };
            }
            high = high.max(e + x.precision() as i64);
        }
    }
    // working() bounds both exponents and precisions before this call.
    let span = if high < low { 0 } else { (high - low) as u64 };
    let width = span + u64::from(usize::BITS - xs.len().leading_zeros());
    // Avoid dense intermediates for widely separated exponents.
    (width <= 4096).then_some(width)
}

type Term<'a> = (&'a [Float], Option<&'a [Float]>);

// Compute all required sums in the same worker scope. Each partial
// sum, including the final merge, fits exactly at the supplied width.
fn totals<const PAR: bool, const N: usize>(terms: [Term<'_>; N], p: u64) -> Result<[Float; N]> {
    let n = terms[0].0.len();
    let run = |r| Float::moment_sums(terms, r, p);
    #[cfg(feature = "parallel")]
    if PAR {
        let grain = 8192usize.div_ceil(N);
        if crate::parallel::workers(n, grain) > 1 {
            let mut parts = crate::parallel::chunks(n, grain, run).into_iter();
            let mut total = parts.next().unwrap()?;
            for part in parts {
                for (sum, addend) in total.iter_mut().zip(part?) {
                    *sum = sum.checked_add(&addend, p, Nearest)?;
                }
            }
            return Ok(total);
        }
    }
    run(0..n)
}

// p >= 2*width + 1 covers n*sum(x*y) and sum(x)*sum(y), plus
// a bit for opposite signs. No cancellation loss, including exact zero.
fn delta(n: &Float, xy: &Float, x: &Float, y: &Float, p: u64) -> Result<Float> {
    n.checked_fma(xy, &x.checked_mul(y, p, Nearest)?.neg(), p, Nearest)
}

pub(super) fn average_at<const PAR: bool>(xs: &[Float], bits: u64) -> Result<Float> {
    let mean = crate::float::Average::Mean.reduce::<PAR>(xs, bits, Nearest)?;
    // Descriptive statistics report a positive zero for an all-zero column.
    Ok(if mean.is_zero() {
        Float::zero(bits)
    } else {
        mean
    })
}

// Mean and population standard deviation for normal fits. Keep the
// centered numerator exact even when subtracting a large location.
pub(super) fn normal_fit<const PAR: bool>(xs: &[Float], w: u64) -> Result<Option<(Float, Float)>> {
    let Some(span) = width(xs) else {
        return Ok(None);
    };
    let p = 2 * span + 1;
    let [x, xx] = totals::<PAR, _>([(xs, None), (xs, Some(xs))], p)?;
    let n = num(xs.len(), p);
    let mean = x.checked_div(&n, w, Nearest)?;
    let numerator = delta(&n, &xx, &x, &x, p)?;
    let sigma = numerator.checked_sqrt_ratio(&n.checked_mul(&n, p, Nearest)?, w, Nearest)?;
    Ok(Some((mean, sigma)))
}

pub(super) fn variance_at<const PAR: bool, const ROOT: bool>(
    xs: &[Float],
    sample: bool,
    w: u64,
    bits: u64,
) -> Result<Float> {
    let divisor = usize::from(sample);
    if xs.len() <= divisor {
        return Err(Error::Domain);
    }
    let finish = |s: Float, denom: &Float| {
        if ROOT {
            s.checked_sqrt_ratio(denom, bits, Nearest)
        } else {
            s.checked_div(denom, bits, Nearest)
        }
    };
    let Some(span) = width(xs) else {
        let s = sum(centered(xs, w)?.map(|d| &d * &d), w);
        return finish(s, &num(xs.len() - divisor, w));
    };
    let p = 2 * span + 1;
    let [x, xx] = totals::<PAR, _>([(xs, None), (xs, Some(xs))], p)?;
    let n = num(xs.len(), p);
    let denom = n.checked_mul(&num(xs.len() - divisor, p), p, Nearest)?;
    finish(delta(&n, &xx, &x, &x, p)?, &denom)
}

pub(super) fn covariance_at<const PAR: bool>(
    xs: &[Float],
    ys: &[Float],
    sample: bool,
    bits: u64,
) -> Result<Float> {
    let w = working(bits, xs.iter().chain(ys))?;
    let divisor = usize::from(sample);
    if xs.len() <= divisor || xs.len() != ys.len() {
        return Err(Error::Domain);
    }
    let Some((sx, sy)) = width(xs).zip(width(ys)) else {
        return cross(xs, ys, w)?.checked_div(&num(xs.len() - divisor, w), bits, Nearest);
    };
    let p = sx + sy + 1;
    let [x, y, xy] = totals::<PAR, _>([(xs, None), (ys, None), (xs, Some(ys))], p)?;
    let n = num(xs.len(), p);
    let denom = n.checked_mul(&num(xs.len() - divisor, p), p, Nearest)?;
    delta(&n, &xy, &x, &y, p)?.checked_div(&denom, bits, Nearest)
}

// All three centered products carry the same extra factor n.
pub(super) struct Paired {
    pub x: Float,
    pub y: Float,
    pub xx: Float,
    pub xy: Float,
    pub yy: Float,
}

pub(super) fn paired<const PAR: bool>(xs: &[Float], ys: &[Float]) -> Result<Option<Paired>> {
    let Some((sx, sy)) = width(xs).zip(width(ys)) else {
        return Ok(None);
    };
    let p = 2 * sx.max(sy) + 1;
    let [x, y, xx, xy, yy] = totals::<PAR, _>(
        [
            (xs, None),
            (ys, None),
            (xs, Some(xs)),
            (xs, Some(ys)),
            (ys, Some(ys)),
        ],
        p,
    )?;
    let n = num(xs.len(), p);
    Ok(Some(Paired {
        xx: delta(&n, &xx, &x, &x, p)?,
        xy: delta(&n, &xy, &x, &y, p)?,
        yy: delta(&n, &yy, &y, &y, p)?,
        x,
        y,
    }))
}

pub(super) fn correlation_at<const PAR: bool>(
    xs: &[Float],
    ys: &[Float],
    bits: u64,
) -> Result<Float> {
    let w = working(bits, xs.iter().chain(ys))?;
    if xs.len() != ys.len() || xs.len() < 2 {
        return Err(Error::Domain);
    }
    if let Some(s) = paired::<PAR>(xs, ys)? {
        if s.xx.is_zero() || s.yy.is_zero() {
            return Err(Error::Domain);
        }
        // The centered products are exact. Keep both products exact too,
        // then round sqrt(xy²/(xx*yy)) once and restore the sign.
        let p = 2 * s.xx.precision();
        let den = s.xx.checked_mul(&s.yy, p, Nearest)?;
        let num = s.xy.checked_mul(&s.xy, p, Nearest)?;
        let r = num.checked_sqrt_ratio(&den, bits, Nearest)?;
        return Ok(if s.xy.is_sign_negative() { -r } else { r });
    }
    let den = (second(xs, false, w)? * second(ys, false, w)?).sqrt(w, Nearest) * num(xs.len(), w);
    let numerator = cross(xs, ys, w)?;
    if den.is_zero() {
        return Err(Error::Domain);
    }
    let r = numerator.checked_div(&den, bits, Nearest)?;
    let limit = num(1, bits);
    if r.abs() > limit {
        Ok(if r.is_sign_negative() { -limit } else { limit })
    } else {
        Ok(r)
    }
}

/// Parallel [`mean`]. Each worker accumulates its terms exactly.
#[cfg(feature = "parallel")]
pub fn mean_parallel(xs: &[Float], precision: u64) -> Result<Float> {
    working(precision, xs)?;
    average_at::<true>(xs, precision)
}

/// Parallel [`mean_square`] with identical rounding.
#[cfg(feature = "parallel")]
pub fn mean_square_parallel(xs: &[Float], precision: u64) -> Result<Float> {
    working(precision, xs)?;
    Float::checked_mean_square_parallel(xs, precision, Nearest)
}

/// Parallel [`root_mean_square`] with identical rounding.
#[cfg(feature = "parallel")]
pub fn root_mean_square_parallel(xs: &[Float], precision: u64) -> Result<Float> {
    working(precision, xs)?;
    Float::checked_root_mean_square_parallel(xs, precision, Nearest)
}

/// Parallel [`variance`]. Small samples and very wide exponent ranges
/// use the serial algorithm, as for the other parallel second moments.
#[cfg(feature = "parallel")]
pub fn variance_parallel(xs: &[Float], precision: u64) -> Result<Float> {
    variance_at::<true, false>(xs, false, working(precision, xs)?, precision)
}

/// Parallel [`sample_variance`] with Bessel's correction.
#[cfg(feature = "parallel")]
pub fn sample_variance_parallel(xs: &[Float], precision: u64) -> Result<Float> {
    variance_at::<true, false>(xs, true, working(precision, xs)?, precision)
}

/// Parallel [`std_dev`] with a single final square root.
#[cfg(feature = "parallel")]
pub fn std_dev_parallel(xs: &[Float], precision: u64) -> Result<Float> {
    let w = working(precision, xs)?;
    variance_at::<true, true>(xs, false, w, precision)
}

/// Parallel [`sample_std_dev`] with Bessel's correction.
#[cfg(feature = "parallel")]
pub fn sample_std_dev_parallel(xs: &[Float], precision: u64) -> Result<Float> {
    let w = working(precision, xs)?;
    variance_at::<true, true>(xs, true, w, precision)
}

/// Parallel [`covariance`] with the population divisor.
#[cfg(feature = "parallel")]
pub fn covariance_parallel(xs: &[Float], ys: &[Float], precision: u64) -> Result<Float> {
    covariance_at::<true>(xs, ys, false, precision)
}

/// Parallel [`sample_covariance`] with divisor n − 1.
#[cfg(feature = "parallel")]
pub fn sample_covariance_parallel(xs: &[Float], ys: &[Float], precision: u64) -> Result<Float> {
    covariance_at::<true>(xs, ys, true, precision)
}

/// Parallel Pearson [`correlation`] using shared marginal sums.
#[cfg(feature = "parallel")]
pub fn correlation_parallel(xs: &[Float], ys: &[Float], precision: u64) -> Result<Float> {
    correlation_at::<true>(xs, ys, precision)
}
