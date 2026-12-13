//! Arbitrary-precision discrete Fourier transforms and linear convolution.
//!
//! [`fft`] uses the negative sign in the exponent. [`ifft`] uses the
//! positive sign and divides by the length. Both return frequencies or
//! samples in natural order. The transform uses radix two for power-of-two
//! lengths and Bluestein's chirp convolution otherwise. Both paths take
//! `O(n log n)` complex operations and `O(n)` storage.
//!
//! The precision is the number of bits in each output component. Guard bits
//! reduce roundoff from the butterflies and the recurrence generating the
//! complex phases. Cancellation can still lose relative accuracy. These are
//! approximate numerical transforms, including on integral inputs.
//!
//! Working precision above `2^30 − 1` bits, including guards, yields
//! [`Error::ResourceLimit`]. Inputs whose leading binary exponent exceeds
//! `2^59 − 1` in magnitude yield [`Error::Overflow`], leaving room for
//! products and precision changes.
//!
//! ```
//! use puremp::{Float, Int, RoundingMode::Nearest, fft::convolve_real};
//! let x = [1, 2, 3].map(|n| Float::from_int(&Int::from(n), 100, Nearest));
//! let result = convolve_real(&x, &x, 100)?;
//! let integers: Vec<_> = result.iter().map(|v| v.round_to_int().unwrap()).collect();
//! assert_eq!(integers, [1, 4, 10, 12, 9].map(Int::from));
//! # Ok::<(), puremp::Error>(())
//! ```

use alloc::{vec, vec::Vec};

use crate::{Complex, Error, Float, Int, Result, RoundingMode::Nearest};

type C = Complex<Float>;

fn zero(p: u64) -> C {
    C::new(Float::zero(p), Float::zero(p))
}

fn one(p: u64) -> C {
    C::new(Float::from_int(&Int::ONE, p, Nearest), Float::zero(p))
}

fn rounded(z: &C, p: u64) -> C {
    C::new(z.re.round(p, Nearest), z.im.round(p, Nearest))
}

fn validate(data: &[C]) -> Result<()> {
    if data.iter().any(|z| !z.re.is_finite() || !z.im.is_finite()) {
        return Err(Error::Domain);
    }
    for x in data.iter().flat_map(|z| [&z.re, &z.im]) {
        if x.exponent()
            .is_some_and(|e| (i128::from(e) + i128::from(x.precision()) - 1).abs() >= 1 << 59)
        {
            return Err(Error::Overflow);
        }
    }
    Ok(())
}

fn working_precision(precision: u64, n: usize) -> Result<u64> {
    if precision == 0 {
        return Err(Error::Domain);
    }
    // The phase error of the second-order chirp recurrence can grow as n².
    let w = precision
        .checked_add(24 + 2 * u64::from(usize::BITS - n.leading_zeros()))
        .ok_or(Error::Overflow)?;
    if w >= 1 << 30 {
        return Err(Error::ResourceLimit);
    }
    Ok(w)
}

fn padded_length(n: usize) -> Result<usize> {
    let m = n.checked_next_power_of_two().ok_or(Error::Overflow)?;
    if m > isize::MAX as usize / core::mem::size_of::<C>() {
        return Err(Error::Overflow);
    }
    Ok(m)
}

// First half of the n-th roots of unity in forward transform order.
// Halve the angle starting at -π/2, using sin(θ/2) = sin(θ)/(2 cos(θ/2))
// to avoid cancellation at small angles. Reuse the same roots at each level.
fn roots(n: usize, w: u64) -> Vec<C> {
    debug_assert!(n.is_power_of_two());
    if n <= 2 {
        return vec![one(w)];
    }
    let unit = Float::from_int(&Int::ONE, w, Nearest);
    let half = Float::from_f64(0.5, w, Nearest);
    let mut cosine = Float::zero(w);
    let mut sine = unit.neg();
    for _ in 2..n.ilog2() {
        cosine = unit
            .add(&cosine, w, Nearest)
            .mul(&half, w, Nearest)
            .sqrt(w, Nearest);
        sine = sine.div(&cosine.add(&cosine, w, Nearest), w, Nearest);
    }
    let step = C::new(cosine, sine);
    let mut roots = Vec::with_capacity(n / 2);
    roots.push(one(w));
    for k in 1..n / 4 {
        roots.push(roots[k - 1].mul(&step));
    }
    // Exact quarter-turn, including the axis at k = n/4.
    for k in 0..n / 4 {
        roots.push(C::new(roots[k].im.clone(), roots[k].re.neg()));
    }
    roots
}

fn radix_two(data: &mut [C], roots: &[C]) {
    let n = data.len();
    if n < 2 {
        return;
    }
    let levels = n.ilog2();
    for i in 0..n {
        let j = i.reverse_bits() >> (usize::BITS - levels);
        if i < j {
            data.swap(i, j);
        }
    }
    for level in 1..=levels {
        let width = 1usize << level;
        let stride = n / width;
        for chunk in data.chunks_exact_mut(width) {
            let (left, right) = chunk.split_at_mut(width / 2);
            for (k, (a, b)) in left.iter_mut().zip(right).enumerate() {
                if k != 0 {
                    *b = b.mul(&roots[k * stride]);
                }
                let difference = a.sub(b);
                *a = a.add(b);
                *b = difference;
            }
        }
    }
}

// IFFT(x) = conj(FFT(conj(x))) / n. Fuse conjugation and scaling.
fn finish_inverse(data: &mut [C], w: u64) {
    let n = Float::from_int(&Int::from(data.len()), w, Nearest);
    for x in data {
        x.re = x.re.div(&n, w, Nearest);
        x.im = x.im.neg().div(&n, w, Nearest);
    }
}

// Cyclic convolution on equal-length, power-of-two buffers. Reuse the
// forward transform and its roots for all three transforms.
fn cyclic_product(a: &mut [C], b: &mut [C], w: u64) {
    let roots = roots(a.len(), w);
    radix_two(a, &roots);
    radix_two(b, &roots);
    for (x, y) in a.iter_mut().zip(b) {
        *x = x.mul(y).conj();
    }
    radix_two(a, &roots);
    finish_inverse(a, w);
}

fn bluestein(data: &mut [C], w: u64) -> Result<()> {
    let n = data.len();
    let m = padded_length(n.checked_add(n - 1).ok_or(Error::Overflow)?)?;
    let angle = Float::pi(w, Nearest).div(&Float::from_int(&Int::from(n), w, Nearest), w, Nearest);
    // chirp[k] = exp(-πi k²/n). Consecutive ratios differ by a fixed
    // rotation, so only one evaluation each of sin and cos is needed.
    let mut ratio = C::new(
        angle.checked_cos(w, Nearest)?,
        angle.checked_sin(w, Nearest)?.neg(),
    );
    let rotation = ratio.mul(&ratio);
    let mut phase = one(w);
    let mut a = vec![zero(w); m];
    let mut b = vec![zero(w); m];
    for k in 0..n {
        // 2jk = j² + k² - (j-k)². Use data as storage for the final phases.
        a[k] = data[k].mul(&phase);
        b[k] = phase.conj();
        if k != 0 {
            b[m - k] = b[k].clone();
        }
        data[k] = phase;
        phase = data[k].mul(&ratio);
        ratio = ratio.mul(&rotation);
    }
    cyclic_product(&mut a, &mut b, w);
    for (z, t) in data.iter_mut().zip(a) {
        *z = z.mul(&t);
    }
    Ok(())
}

fn transform(input: &[C], precision: u64, inverse: bool) -> Result<Vec<C>> {
    let n = input.len();
    let w = working_precision(precision, n)?;
    validate(input)?;
    if n == 0 {
        return Ok(Vec::new());
    }
    let mut data: Vec<_> = input
        .iter()
        .map(|z| {
            let mut z = rounded(z, w);
            if inverse {
                z.im = z.im.neg();
            }
            z
        })
        .collect();
    if n.is_power_of_two() {
        radix_two(&mut data, &roots(n, w));
    } else {
        bluestein(&mut data, w)?;
    }
    if inverse {
        finish_inverse(&mut data, w);
    }
    for z in &mut data {
        *z = rounded(z, precision);
    }
    Ok(data)
}

/// Computes `X[k] = Σ x[j] exp(-2πi jk/n)` at any input length.
/// An empty slice transforms to an empty vector. Returns [`Error::Domain`]
/// for nonfinite input or zero precision, and [`Error::Overflow`] for
/// unrepresentable workspace dimensions or precision. Bluestein transforms
/// may return [`Error::ResourceLimit`] if the starting phase cannot be
/// certified within the checked trigonometric functions' budget.
pub fn fft(input: &[Complex<Float>], precision: u64) -> Result<Vec<Complex<Float>>> {
    transform(input, precision, false)
}

/// Inverse of [`fft`], using the positive exponential and normalization
/// `1/n`. Input restrictions and errors are the same as for [`fft`].
pub fn ifft(input: &[Complex<Float>], precision: u64) -> Result<Vec<Complex<Float>>> {
    transform(input, precision, true)
}

/// Computes the linear convolution `c[k] = Σ a[j] b[k-j]`, with samples
/// outside the inputs treated as zero. For two nonempty inputs the output
/// has length `a.len() + b.len() - 1`. Otherwise it is empty. Uses a single
/// padded FFT length. Errors are as for [`fft`].
pub fn convolve(
    a: &[Complex<Float>],
    b: &[Complex<Float>],
    precision: u64,
) -> Result<Vec<Complex<Float>>> {
    validate(a)?;
    validate(b)?;
    if precision == 0 {
        return Err(Error::Domain);
    }
    if a.is_empty() || b.is_empty() {
        return Ok(Vec::new());
    }
    let n = a.len().checked_add(b.len() - 1).ok_or(Error::Overflow)?;
    let m = padded_length(n)?;
    let w = working_precision(precision, m)?;
    let pad = |input: &[C]| {
        let mut buffer = Vec::with_capacity(m);
        buffer.extend(input.iter().map(|z| rounded(z, w)));
        buffer.resize(m, zero(w));
        buffer
    };
    let mut x = pad(a);
    let mut y = pad(b);
    cyclic_product(&mut x, &mut y, w);
    x.truncate(n);
    for z in &mut x {
        *z = rounded(z, precision);
    }
    Ok(x)
}

/// Real-valued linear convolution, with the same precision and length
/// rules as [`convolve`]. Discards the imaginary roundoff residual.
pub fn convolve_real(a: &[Float], b: &[Float], precision: u64) -> Result<Vec<Float>> {
    let embed = |x: &[Float]| {
        x.iter()
            .map(|v| C::new(v.clone(), Float::zero(v.precision())))
            .collect::<Vec<_>>()
    };
    Ok(convolve(&embed(a), &embed(b), precision)?
        .into_iter()
        .map(|z| z.re)
        .collect())
}
