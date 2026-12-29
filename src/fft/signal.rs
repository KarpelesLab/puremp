//! Linear products of real signals.
use super::*;

mod plan;
pub use plan::RealConvolutionPlan;

#[derive(Clone, Copy)]
enum Operation {
    Convolution,
    Correlation,
    Autocorrelation,
}

/// Real-valued linear convolution with the same precision and length
/// rules as [`convolve`]. Short products use direct dot products. The FFT
/// path uses independent packed real transforms so different overall
/// scales do not interfere. Passing the same slice twice needs just one
/// forward transform. For repeated calls with the same kernel, reuse a
/// [`RealConvolutionPlan`].
pub fn convolve_real(a: &[Float], b: &[Float], precision: u64) -> Result<Vec<Float>> {
    real_product::<false>(a, b, precision)
}

/// Parallel [`convolve_real`] preserving the serial transform order.
#[cfg(feature = "parallel")]
pub fn convolve_real_parallel(a: &[Float], b: &[Float], precision: u64) -> Result<Vec<Float>> {
    real_product::<true>(a, b, precision)
}

pub(super) fn real_product<const PAR: bool>(
    a: &[Float],
    b: &[Float],
    p: u64,
) -> Result<Vec<Float>> {
    linear::<PAR>(a, b, p, Operation::Convolution)
}

/// Unnormalized linear cross-correlation of real signals. The value at
/// lag ℓ is the sum of `a[j + ℓ] * b[j]` over all overlapping samples.
/// Lags run from `-(b.len() - 1)` through `a.len() - 1` in order, so
/// zero lag has index `b.len() - 1`. An empty input gives an empty result.
///
/// Algorithm selection, precision and errors follow [`convolve_real`].
///
/// ```
/// use puremp::{Float, RoundingMode::Nearest, fft::correlate_real};
/// let sample = |x| Float::from_f64(x, 96, Nearest);
/// let x = [1., 2., 3.].map(sample);
/// let y = [4., 5.].map(sample);
/// let r = correlate_real(&x, &y, 96)?;
/// assert_eq!(r, [5., 14., 23., 12.].map(sample));
/// # Ok::<(), puremp::Error>(())
/// ```
pub fn correlate_real(a: &[Float], b: &[Float], precision: u64) -> Result<Vec<Float>> {
    linear::<false>(a, b, precision, Operation::Correlation)
}

/// Parallel [`correlate_real`] with identical rounding.
#[cfg(feature = "parallel")]
pub fn correlate_real_parallel(a: &[Float], b: &[Float], precision: u64) -> Result<Vec<Float>> {
    linear::<true>(a, b, precision, Operation::Correlation)
}

/// Unnormalized linear autocorrelation at nonnegative lags.
/// Entry `k` approximates the sum of `input[j + k] * input[j]` over
/// overlapping samples. The output has the input length, and its first
/// entry for a nonempty signal is the signal energy. The FFT path uses
/// one forward spectrum. Precision and errors follow [`convolve_real`].
pub fn autocorrelate_real(input: &[Float], precision: u64) -> Result<Vec<Float>> {
    linear::<false>(input, input, precision, Operation::Autocorrelation)
}

/// Parallel [`autocorrelate_real`] with identical rounding.
#[cfg(feature = "parallel")]
pub fn autocorrelate_real_parallel(input: &[Float], precision: u64) -> Result<Vec<Float>> {
    linear::<true>(input, input, precision, Operation::Autocorrelation)
}

// The direct path rounds each lag just once. Single- and double-limb
// products have specialized accumulators, making them competitive with
// FFTs up to larger kernels. Estimate work using input precision because
// an exact dot product consumes all of the original significands.
fn direct_weight(bits: u64, p: u64) -> usize {
    match bits {
        0..=128 => 28,
        129..=256 if bits <= 2 * p => 10,
        257..=512 if bits <= 2 * p => 6,
        _ if bits <= 2 * p => 4,
        _ => 0,
    }
}

// Estimate transform work in units of real samples times radix-two
// stages. One complete product needs three transforms. Overlap-save
// needs one kernel transform plus two for each output block. Keep
// balanced inputs on the full transform, including self-products.
fn fft_cost(len: usize, n: usize, taps: usize) -> (usize, u128) {
    let cost = |size: usize, transforms: usize| {
        size as u128 * u128::from(size.ilog2()) * transforms as u128
    };
    let mut best = (n, cost(n, 3));
    if taps <= len / 4 {
        let mut size = taps.next_power_of_two().max(2);
        while size < n {
            let blocks = len.div_ceil(size - taps + 1);
            let work = cost(size, 2 * blocks + 1);
            if work < best.1 {
                best = (size, work);
            }
            size *= 2;
        }
    }
    best
}

// The kernel is in correlation order. For convolution reverse it once,
// then each output sample reads a contiguous window in both inputs.
fn direct<const PAR: bool>(
    input: &[Float],
    kernel: &[Float],
    first: usize,
    output: &mut [Float],
    p: u64,
) -> Result<()> {
    let fill = |start: usize, part: &mut [Float]| -> Result<()> {
        let mut scratch = FloatScratch::new();
        for (k, out) in (first + start..).zip(part) {
            let i = k.saturating_sub(kernel.len() - 1);
            let j = (kernel.len() - 1).saturating_sub(k);
            let len = (input.len() - i).min(kernel.len() - j);
            if out.precision() != p {
                *out = Float::zero(p);
            }
            scratch.dot_into(out, &input[i..i + len], &kernel[j..j + len], Nearest)?;
        }
        Ok(())
    };
    #[cfg(feature = "parallel")]
    if PAR {
        let grain = 16384usize.div_ceil(kernel.len().min(input.len()));
        let jobs = crate::parallel::workers(output.len(), grain);
        if jobs > 1 {
            let size = output.len().div_ceil(jobs);
            let mut tasks: Vec<_> = output.chunks_mut(size).map(|part| (part, Ok(()))).collect();
            crate::parallel::for_each_chunk_mut(&mut tasks, 1, |i, task| {
                let (part, result) = &mut task[0];
                *result = fill(i * size, part);
            });
            return tasks.into_iter().try_for_each(|(_, result)| result);
        }
    }
    fill(0, output)
}

fn linear<const PAR: bool>(a: &[Float], b: &[Float], p: u64, op: Operation) -> Result<Vec<Float>> {
    validate_values(a.iter())?;
    let same = core::ptr::eq(a, b);
    if !same {
        validate_values(b.iter())?;
    }
    if p == 0 {
        return Err(Error::Domain);
    }
    if a.is_empty() || b.is_empty() {
        return Ok(Vec::new());
    }
    let len = a.len().checked_add(b.len() - 1).ok_or(Error::Overflow)?;
    let n = padded_length(len)?;
    let w = working_precision(p, n)?;
    let (long, short) = if a.len() < b.len() { (b, a) } else { (a, b) };
    let bits = a.iter().chain(b).map(Float::precision).max().unwrap();
    let weight = direct_weight(bits, p);
    let (size, work) = fft_cost(len, n, short.len());
    if n == 1 || 3 * long.len() as u128 * short.len() as u128 <= work * weight as u128 {
        let auto = matches!(op, Operation::Autocorrelation);
        let mut output = vec![Float::zero(p); if auto { a.len() } else { len }];
        if matches!(op, Operation::Convolution) {
            let reversed: Vec<_> = short.iter().rev().cloned().collect();
            direct::<PAR>(long, &reversed, 0, &mut output, p)?;
        } else if same {
            // Real autocorrelation is even. Compute only nonnegative
            // lags, including for a full correlation with the same slice.
            let center = if auto { 0 } else { a.len() - 1 };
            let (left, right) = output.split_at_mut(center);
            direct::<PAR>(a, b, a.len() - 1, right, p)?;
            for (out, x) in left.iter_mut().rev().zip(&right[1..]) {
                *out = x.clone();
            }
        } else {
            direct::<PAR>(a, b, 0, &mut output, p)?;
        }
        return Ok(output);
    }
    let correlate = !matches!(op, Operation::Convolution);
    if size < n {
        let filter = plan::Filter::new::<PAR>(short, size, p, w);
        let mut output = vec![Float::zero(p); len];
        filter.run::<PAR>(long, &mut output, &mut FftWorkspace::new(), correlate);
        if correlate && a.len() < b.len() {
            // Swapping the input and kernel reverses the lag order.
            output.reverse();
        }
        return Ok(output);
    }
    let roots = roots(n, w);
    let mut x = spectrum::<PAR>(a, &roots, w);
    let y = (!same).then(|| spectrum::<PAR>(b, &roots, w));
    multiply::<PAR>(&mut x, y.as_deref(), correlate, w);
    drop(y);
    real::unpack::<PAR>(&mut x, &roots, w);
    // In a circular correlation the negative lags wrap around the end.
    // Drop the unused padding before bringing those lags to the front.
    let (front, back) = match op {
        Operation::Convolution => (len, 0),
        Operation::Correlation => (a.len(), b.len() - 1),
        Operation::Autocorrelation => (a.len(), 0),
    };
    let mut output = Vec::with_capacity(front + back);
    for (i, mut x) in x.into_iter().flat_map(|v| [v.re, v.im]).enumerate() {
        if i < front || i >= n - back {
            x.round_assign(p, Nearest)?;
            output.push(x);
        }
    }
    output.rotate_right(back);
    Ok(output)
}

fn forward<const PAR: bool>(x: &mut [C], roots: &[C], w: u64) {
    radix_two::<PAR>(x, roots);
    real::split::<PAR, false>(x, roots, w);
}

fn spectrum<const PAR: bool>(input: &[Float], roots: &[C], w: u64) -> Vec<C> {
    let mut x = Vec::with_capacity(roots.len());
    real::pack(input.iter(), &mut x, w);
    x.resize(roots.len(), zero(w));
    forward::<PAR>(&mut x, roots, w);
    x
}

fn multiply<const PAR: bool>(x: &mut [C], y: Option<&[C]>, correlate: bool, w: u64) {
    // DC and Nyquist are two independent real bins in the first slot.
    let axes = y.map_or(&x[0], |v| &v[0]);
    x[0] = C::new(
        x[0].re.mul(&axes.re, w, Nearest),
        x[0].im.mul(&axes.im, w, Nearest),
    );
    batches::<PAR>(&mut x[1..], 256, |start, part| {
        let mut work = Butterfly::new(w);
        for (k, v) in (start + 1..).zip(part) {
            if let Some(y) = y {
                // X·conj(Y) = conj(conj(X)·Y). Conjugating X avoids
                // copying a shared right-hand spectrum for every bin.
                if correlate {
                    v.im.neg_assign();
                }
                work.product(v, &y[k]);
                core::mem::swap(v, &mut work.temp);
                if correlate {
                    v.im.neg_assign();
                }
            } else if correlate {
                // The self-correlation spectrum is |X|².
                work.mul.square_into(&mut work.ac, &v.re, Nearest).unwrap();
                work.mul.square_into(&mut work.bd, &v.im, Nearest).unwrap();
                work.scratch
                    .add_into(&mut v.re, &work.ac, &work.bd, Nearest)
                    .unwrap();
                v.im = Float::zero(w);
            } else {
                work.product(v, v);
                core::mem::swap(v, &mut work.temp);
            }
        }
    });
}
