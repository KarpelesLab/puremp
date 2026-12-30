//! Complex linear convolution and conjugated correlation.
use super::*;

/// Linear cross-correlation of complex signals, without normalization.
/// Lag ℓ is `Σ a[j + ℓ] * conj(b[j])` over overlapping samples. As
/// in [`correlate_real`], the first lag is `1 - b.len()` and the last
/// is `a.len() - 1`. The zero lag is at index `b.len() - 1`. If either
/// input is empty the result is empty. Precision, algorithm selection
/// and error conventions follow [`convolve`].
///
/// ```
/// use puremp::{Complex, Float, RoundingMode::Nearest, correlate};
/// let f = |v| Float::from_f64(v, 80, Nearest);
/// let i = Complex::new(f(0.), f(1.));
/// let x = [Complex::new(f(2.), f(3.))];
/// assert_eq!(correlate(&x, &[i], 80)?, [Complex::new(f(3.), f(-2.))]);
/// # Ok::<(), puremp::Error>(())
/// ```
pub fn correlate(a: &[C], b: &[C], precision: u64) -> Result<Vec<C>> {
    linear_complex::<false>(a, b, precision, Operation::Correlation)
}

/// Parallel [`correlate`] with identical rounding.
#[cfg(feature = "parallel")]
pub fn correlate_parallel(a: &[C], b: &[C], precision: u64) -> Result<Vec<C>> {
    linear_complex::<true>(a, b, precision, Operation::Correlation)
}

/// Complex linear autocorrelation at nonnegative lags, including the
/// signal energy at lag zero. Returns one value per input sample.
/// Negative lags are the complex conjugates of the corresponding
/// positive lags. The FFT path uses one forward transform.
/// See [`correlate`] for precision and error conventions.
pub fn autocorrelate(input: &[C], precision: u64) -> Result<Vec<C>> {
    linear_complex::<false>(input, input, precision, Operation::Autocorrelation)
}

/// Parallel [`autocorrelate`] with identical rounding.
#[cfg(feature = "parallel")]
pub fn autocorrelate_parallel(input: &[C], precision: u64) -> Result<Vec<C>> {
    linear_complex::<true>(input, input, precision, Operation::Autocorrelation)
}

pub(in crate::fft) fn complex_product<const PAR: bool>(a: &[C], b: &[C], p: u64) -> Result<Vec<C>> {
    linear_complex::<PAR>(a, b, p, Operation::Convolution)
}

// Full products are indexed from zero. For autocorrelation we skip
// the negative lags. A reversed iterator supplies the second operand
// of a convolution without making a reversed copy.
fn direct_complex<const PAR: bool>(a: &[C], b: &[C], p: u64, op: Operation) -> Result<Vec<C>> {
    let first = if matches!(op, Operation::Autocorrelation) {
        b.len() - 1
    } else {
        0
    };
    let len = a.len() + b.len() - 1 - first;
    let value = |index: usize| {
        let k = index + first;
        let i = k.saturating_sub(b.len() - 1);
        let j = (b.len() - 1).saturating_sub(k);
        let n = (a.len() - i).min(b.len() - j);
        let left = &a[i..i + n];
        if matches!(op, Operation::Convolution) {
            let end = b.len() - j;
            C::dot_pairs::<false>(left.iter().zip(b[end - n..end].iter().rev()), p, Nearest)
        } else {
            C::checked_inner_product(&b[j..j + n], left, p, Nearest)
        }
    };
    #[cfg(feature = "parallel")]
    if PAR {
        let grain = 4096usize.div_ceil(a.len().min(b.len()));
        if crate::parallel::workers(len, grain) > 1 {
            let parts =
                crate::parallel::chunks(len, grain, |r| r.map(value).collect::<Result<Vec<_>>>());
            let mut out = Vec::with_capacity(len);
            for part in parts {
                out.extend(part?);
            }
            return Ok(out);
        }
    }
    (0..len).map(value).collect()
}

fn linear_complex<const PAR: bool>(a: &[C], b: &[C], p: u64, op: Operation) -> Result<Vec<C>> {
    validate(a)?;
    let same = core::ptr::eq(a, b);
    if !same {
        validate(b)?;
    }
    if p == 0 {
        return Err(Error::Domain);
    }
    if a.is_empty() || b.is_empty() {
        return Ok(Vec::new());
    }
    let len = a.len().checked_add(b.len() - 1).ok_or(Error::Overflow)?;
    let m = padded_length(len)?;
    let w = working_precision(p, m)?;
    // Each exact term has four real products. The comparable FFT
    // works with full complex spectra instead of packed real ones.
    let bits = a
        .iter()
        .chain(b)
        .map(|z| z.re.precision().max(z.im.precision()))
        .max()
        .unwrap();
    let weight = match bits {
        0..=64 => 18,
        65..=128 => 14,
        129..=256 if bits <= 2 * p => 4,
        _ => direct_weight(bits, p) / 2,
    };
    if m == 1
        || a.len() as u128 * b.len() as u128 <= (m as u128) * u128::from(m.ilog2()) * weight as u128
    {
        return direct_complex::<PAR>(a, b, p, op);
    }
    let pad = |input: &[C]| {
        let mut buffer = Vec::with_capacity(m);
        buffer.extend(input.iter().map(|z| rounded(z, w)));
        buffer.resize(m, zero(w));
        buffer
    };
    let mut x = pad(a);
    let roots = roots(m, w);
    let y = (!same).then(|| {
        let mut y = pad(b);
        radix_two::<PAR>(&mut y, &roots);
        y
    });
    if matches!(op, Operation::Convolution) {
        spectral_product::<PAR, false>(&mut x, y.as_deref(), &roots, w);
        x.truncate(len);
    } else {
        spectral_product::<PAR, true>(&mut x, y.as_deref(), &roots, w);
        if same {
            x[0].im = Float::zero(w);
            if matches!(op, Operation::Correlation) {
                for k in 1..a.len() {
                    x[m - k] = x[k].conj();
                }
            }
        }
        if matches!(op, Operation::Autocorrelation) {
            x.truncate(a.len());
        } else {
            // Negative lags wrap to the end of the padded spectrum.
            x.rotate_right(b.len() - 1);
            x.truncate(len);
        }
    }
    for z in &mut x {
        round_output(z, p);
    }
    Ok(x)
}
