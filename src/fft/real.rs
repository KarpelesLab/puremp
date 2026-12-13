//! Hermitian half spectra of real signals.
use super::*;

/// Computes the nonnegative frequencies of a real signal. Returns bins
/// 0 through floor(n/2), or an empty vector for an empty input. The DC
/// and (for even n) Nyquist bins have zero imaginary component.
///
/// Power-of-two lengths pack adjacent samples into a half-length FFT.
/// Other lengths use the arbitrary-length complex transform. Precision
/// and error conventions are those of [`super::fft`].
///
/// ```
/// use puremp::{Float, Int, RoundingMode::Nearest, rfft, irfft};
/// let x = [1, 0, 0, 0].map(|i| Float::from_int(&Int::from(i), 80, Nearest));
/// let bins = rfft(&x, 80)?;
/// assert_eq!(bins.len(), 3);
/// assert_eq!(irfft(&bins, x.len(), 80)?, x);
/// # Ok::<(), puremp::Error>(())
/// ```
pub fn rfft(input: &[Float], precision: u64) -> Result<Vec<C>> {
    forward::<false>(input, precision)
}

/// Parallel [`rfft`] with identical rounding.
#[cfg(feature = "parallel")]
pub fn rfft_parallel(input: &[Float], precision: u64) -> Result<Vec<C>> {
    forward::<true>(input, precision)
}

/// Inverts the nonnegative frequencies returned by [`rfft`], including
/// normalization by the original signal length. Supply the original
/// length to distinguish even and odd signals. Returns [`Error::Domain`]
/// for a mismatched bin count or a nonreal DC or Nyquist bin.
pub fn irfft(input: &[C], len: usize, precision: u64) -> Result<Vec<Float>> {
    inverse::<false>(input, len, precision)
}

/// Parallel [`irfft`] with identical rounding.
#[cfg(feature = "parallel")]
pub fn irfft_parallel(input: &[C], len: usize, precision: u64) -> Result<Vec<Float>> {
    inverse::<true>(input, len, precision)
}

fn bins(n: usize) -> usize {
    n / 2 + usize::from(n != 0)
}

fn forward<const PAR: bool>(input: &[Float], p: u64) -> Result<Vec<C>> {
    let n = input.len();
    let w = working_precision(p, n)?;
    if n < 2 || !n.is_power_of_two() {
        let plan = FftPlan::build::<PAR>(n, p)?;
        let x: Vec<_> = input
            .iter()
            .map(|v| C::new(v.clone(), Float::zero(p)))
            .collect();
        plan.check(&x)?;
        let mut y = plan.transform::<PAR>(&x, false);
        y.truncate(bins(n));
        if n != 0 {
            y[0].im = Float::zero(p);
            if n.is_multiple_of(2) {
                y[n / 2].im = Float::zero(p);
            }
        }
        return Ok(y);
    }
    let m = n / 2;
    let mut z: Vec<_> = input
        .as_chunks::<2>()
        .0
        .iter()
        .map(|[a, b]| C::new(a.clone(), b.clone()))
        .collect();
    validate(&z)?;
    for v in &mut z {
        round_output(v, w);
    }
    let roots = roots(n, w);
    radix_two::<PAR>(&mut z, &roots);
    let mut y = vec![zero(w); m + 1];
    // Z = FFT(even + i·odd). E and O follow from Z[k] and conj(Z[m-k]).
    // X[k] = E[k] + W^k O[k]. Treat the two real axes separately.
    y[0].re = z[0].re.add(&z[0].im, p, Nearest);
    y[m].re = z[0].re.sub(&z[0].im, p, Nearest);
    y[0].im = Float::zero(p);
    y[m].im = Float::zero(p);
    batches::<PAR>(&mut y[1..m], 256, |start, part| {
        for (k, dst) in (start + 1..).zip(part) {
            let (a, b) = (&z[k], &z[m - k]);
            let even = C::new(&a.re + &b.re, &a.im - &b.im);
            let odd = C::new(&a.im + &b.im, &b.re - &a.re);
            let t = product(&roots[k], &odd);
            *dst = half(C::new(&even.re + &t.re, &even.im + &t.im));
            round_output(dst, p);
        }
    });
    Ok(y)
}

fn half(mut z: C) -> C {
    z.re.checked_ldexp_assign(-1).unwrap();
    z.im.checked_ldexp_assign(-1).unwrap();
    z
}

fn inverse<const PAR: bool>(input: &[C], n: usize, p: u64) -> Result<Vec<Float>> {
    if input.len() != bins(n)
        || (n != 0
            && (!input[0].im.is_zero() || (n.is_multiple_of(2) && !input[n / 2].im.is_zero())))
    {
        return Err(Error::Domain);
    }
    let w = working_precision(p, n)?;
    validate(input)?;
    if n < 2 || !n.is_power_of_two() {
        let plan = FftPlan::build::<PAR>(n, p)?;
        let mut full = input.to_vec();
        full.extend((input.len()..n).map(|k| input[n - k].conj()));
        return Ok(plan
            .transform::<PAR>(&full, true)
            .into_iter()
            .map(|x| x.re)
            .collect());
    }
    let m = n / 2;
    let roots = roots(n, w);
    let bins: Vec<_> = input.iter().map(|x| rounded(x, w)).collect();
    let mut z = vec![zero(w); m];
    // conj(Z[k]) = conj(E[k] + i·O[k]), where 2O[k] =
    // conj(W^k)·(X[k] - conj(X[m-k])). Conjugate before the forward FFT.
    batches::<PAR>(&mut z, 256, |start, part| {
        for (k, out) in (start..).zip(part) {
            let (a, b) = (&bins[k], &bins[m - k]);
            let dif = C::new(&a.re - &b.re, &a.im + &b.im);
            let odd = product(&roots[k].conj(), &dif);
            *out = half(C::new((&a.re + &b.re) - odd.im, (&b.im - &a.im) - odd.re));
        }
    });
    radix_two::<PAR>(&mut z, &roots);
    finish_inverse::<PAR>(&mut z, w);
    let mut out = Vec::with_capacity(n);
    for mut v in z {
        round_output(&mut v, p);
        out.extend([v.re, v.im]);
    }
    Ok(out)
}
