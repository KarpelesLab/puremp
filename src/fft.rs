//! Arbitrary-precision Fourier, cosine and sine transforms, convolution and correlation.
//!
//! For real signals, [`rfft`] and [`irfft`] use only the nonnegative
//! frequencies. On a midpoint grid, [`dct`] gives cosine coefficients
//! and [`dst_ii`] gives sine coefficients. [`dst_i`] and [`idst_i`] use
//! interior points between zero boundary values. Reuse [`FftPlan`],
//! [`DctPlan`] or [`DstIPlan`] for repeated
//! transforms at the same length and precision. For periodic signals,
//! [`resample_real`] changes the sampling grid and [`analytic_signal`]
//! adds a quadrature component. [`RealConvolutionPlan`]
//! filters signals of different lengths with one kernel. The `matrix` feature
//! adds two-dimensional transforms of rectangular matrices with
//! `fft2`, `rfft2`, `dct2`, `dst_i2`, `dst_ii2` and their normalized inverses.
//!
//! With the `poly` feature, `Poly::mul_fft` multiplies float, complex float
//! or integer polynomials. Integers use exact modular transforms.
//! [`fft`] uses the negative sign in the exponent. [`ifft`] uses the
//! positive sign and divides by the length. Both return frequencies or
//! samples in natural order. The transform uses prime radices through 31.
//! Lengths with larger factors use Bluestein's chirp convolution, optionally
//! combined with small-radix stages to reduce padding. All paths take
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

use crate::{Complex, Error, Float, FloatScratch, Int, Result, RoundingMode::Nearest};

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

// All components and intermediate exponents are bounded by validate().
fn round_output(z: &mut C, p: u64) {
    z.re.round_assign(p, Nearest).unwrap();
    z.im.round_assign(p, Nearest).unwrap();
}

// Keep the component operation and rounding order of Complex::mul while
// borrowing the input significands in the four scalar products.
fn product(a: &C, b: &C) -> C {
    let re = &a.re * &b.re - &a.im * &b.im;
    let im = &a.re * &b.im + &a.im * &b.re;
    C::new(re, im)
}

fn validate(data: &[C]) -> Result<()> {
    validate_values(data.iter().flat_map(|z| [&z.re, &z.im]))
}

fn validate_values<'a>(values: impl Iterator<Item = &'a Float> + Clone) -> Result<()> {
    if values.clone().any(|v| !v.is_finite()) {
        return Err(Error::Domain);
    }
    for x in values {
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
    // The errors of the phase and chirp recurrences can grow as n².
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

// Halve the rotation, retaining small sines without cancellation.
fn half_angle(z: &C, w: u64) -> C {
    let two_cos = (&one(w).re + &z.re).ldexp(1).sqrt(w, Nearest);
    C::new(two_cos.ldexp(-1), z.im.div(&two_cos, w, Nearest))
}

// First half of the n-th roots of unity in forward transform order.
// Halve the angle starting at -π/2, using sin(θ/2) = sin(θ)/(2 cos(θ/2))
// to avoid cancellation at small angles. Reuse the same roots at each level.
fn roots(n: usize, w: u64) -> Vec<C> {
    debug_assert!(n.is_power_of_two());
    if n <= 2 {
        return vec![one(w)];
    }
    let mut step = C::new(Float::zero(w), -one(w).re);
    for _ in 2..n.ilog2() {
        step = half_angle(&step, w);
    }
    let mut roots = Vec::with_capacity(n / 2);
    roots.push(one(w));
    for k in 1..n / 4 {
        roots.push(product(&roots[k - 1], &step));
    }
    // Exact quarter-turn, including the axis at k = n/4.
    for k in 0..n / 4 {
        roots.push(C::new(roots[k].im.clone(), roots[k].re.neg()));
    }
    roots
}

fn radix_two<const PAR: bool>(data: &mut [C], roots: &[C]) {
    let n = data.len();
    if n < 2 {
        return;
    }
    // Packed real transforms use every other root of the full period.
    let period = n.max(2 * roots.len());
    let levels = n.ilog2();
    for i in 0..n {
        let j = i.reverse_bits() >> (usize::BITS - levels);
        if i < j {
            data.swap(i, j);
        }
    }
    // After bit reversal the first stages of every aligned subtransform
    // are independent. Run them together to avoid spawning at every level.
    #[cfg(feature = "parallel")]
    if PAR && n >= 512 {
        let jobs = crate::parallel::workers(n, 256);
        if jobs > 1 {
            let shared = jobs.ilog2();
            let block = n >> shared;
            crate::parallel::for_each_chunk_mut(data, block, |_, part| {
                stages(part, roots, period, levels - shared);
            });
            // All remaining butterflies pair positions at identical offsets
            // within two different blocks. Give each worker a strip from
            // every block, then it can finish every level independently.
            let blocks = n / block;
            let pieces = blocks.min(block);
            let size = block / pieces;
            let mut strips: Vec<Vec<&mut [C]>> =
                (0..pieces).map(|_| Vec::with_capacity(blocks)).collect();
            for row in data.chunks_exact_mut(block) {
                for (col, entries) in strips.iter_mut().zip(row.chunks_exact_mut(size)) {
                    col.push(entries);
                }
            }
            crate::parallel::for_each_chunk_mut(&mut strips, 1, |i, task| {
                let mut op = Butterfly::new(roots[0].re.precision());
                for level in 1..=shared {
                    let width = 1usize << level;
                    for group in task[0].chunks_exact_mut(width) {
                        let (left, right) = group.split_at_mut(width / 2);
                        for (j, (l, r)) in left.iter_mut().zip(right).enumerate() {
                            op.apply(l, r, roots, period / (block * width), j * block + i * size);
                        }
                    }
                }
            });
            return;
        }
    }
    stages(data, roots, period, levels);
}

fn stages(data: &mut [C], roots: &[C], n: usize, last: u32) {
    let mut op = Butterfly::new(data[0].re.precision());
    for level in 1..=last {
        let width = 1usize << level;
        let stride = n / width;
        for chunk in data.chunks_exact_mut(width) {
            let (left, right) = chunk.split_at_mut(width / 2);
            op.apply(left, right, roots, stride, 0);
        }
    }
}

// Keep the full-width product buffers separate from the narrower sums.
// Swaps return each old destination for reuse on the next butterfly.
struct Butterfly {
    scratch: FloatScratch,
    mul: FloatScratch,
    ac: Float,
    bd: Float,
    temp: C,
    sum: C,
}

impl Butterfly {
    fn new(w: u64) -> Self {
        Self {
            scratch: FloatScratch::new(),
            mul: FloatScratch::new(),
            ac: Float::zero(w),
            bd: Float::zero(w),
            temp: zero(w),
            sum: zero(w),
        }
    }

    // Evaluate the four products in the same order as Complex::mul.
    // The caller swaps the output with an old destination of precision w.
    fn product(&mut self, a: &C, b: &C) {
        self.mul
            .mul_into(&mut self.ac, &a.re, &b.re, Nearest)
            .unwrap();
        self.mul
            .mul_into(&mut self.bd, &a.im, &b.im, Nearest)
            .unwrap();
        self.scratch
            .sub_into(&mut self.temp.re, &self.ac, &self.bd, Nearest)
            .unwrap();
        self.mul
            .mul_into(&mut self.ac, &a.re, &b.im, Nearest)
            .unwrap();
        self.mul
            .mul_into(&mut self.bd, &a.im, &b.re, Nearest)
            .unwrap();
        self.scratch
            .add_into(&mut self.temp.im, &self.ac, &self.bd, Nearest)
            .unwrap();
    }

    // Replace a bin by its squared magnitude.
    fn power(&mut self, v: &mut C) {
        self.mul.square_into(&mut self.ac, &v.re, Nearest).unwrap();
        self.mul.square_into(&mut self.bd, &v.im, Nearest).unwrap();
        self.scratch
            .add_into(&mut v.re, &self.ac, &self.bd, Nearest)
            .unwrap();
        v.im = Float::zero(v.re.precision());
    }

    // All values are finite, at the working precision. The exponent
    // bounds checked before a transform leave room for every intermediate.
    fn apply(&mut self, left: &mut [C], right: &mut [C], roots: &[C], stride: usize, start: usize) {
        for (k, (a, b)) in (start..).zip(left.iter_mut().zip(right)) {
            if k != 0 {
                // At a quarter-turn the root is exactly -i. Keep the
                // full formula on axes so addition still sets zero signs.
                let r = &roots[k * stride];
                if 2 * k * stride == roots.len() && !b.im.is_zero() && !b.re.is_zero() {
                    core::mem::swap(&mut b.re, &mut b.im);
                    b.im.neg_assign();
                } else {
                    self.product(b, r);
                    core::mem::swap(b, &mut self.temp);
                }
            }
            self.pair(a, b);
        }
    }

    fn pair(&mut self, a: &mut C, b: &mut C) {
        let Self {
            temp, sum, scratch, ..
        } = self;
        scratch
            .add_into(&mut sum.re, &a.re, &b.re, Nearest)
            .unwrap();
        scratch
            .add_into(&mut sum.im, &a.im, &b.im, Nearest)
            .unwrap();
        scratch
            .sub_into(&mut temp.re, &a.re, &b.re, Nearest)
            .unwrap();
        scratch
            .sub_into(&mut temp.im, &a.im, &b.im, Nearest)
            .unwrap();
        core::mem::swap(b, temp);
        core::mem::swap(a, sum);
    }
}

// Provide each worker with a contiguous range, including its offset.
fn batches<const PAR: bool, T: Send>(
    data: &mut [T],
    grain: usize,
    f: impl Fn(usize, &mut [T]) + Sync,
) {
    #[cfg(feature = "parallel")]
    if PAR {
        let jobs = crate::parallel::workers(data.len(), grain);
        if jobs > 1 {
            let size = data.len().div_ceil(jobs);
            crate::parallel::for_each_chunk_mut(data, size, |i, part| f(i * size, part));
            return;
        }
    }
    #[cfg(not(feature = "parallel"))]
    let _ = grain;
    f(0, data)
}

// IFFT(x) = conj(FFT(conj(x))) / n. Fuse conjugation and scaling.
fn finish_inverse<const PAR: bool>(data: &mut [C], w: u64) {
    if data.len().is_power_of_two() {
        let shift = -i64::from(data.len().ilog2());
        batches::<PAR, _>(data, 8192, |_, part| {
            for x in part {
                x.re.checked_ldexp_assign(shift).unwrap();
                x.im.checked_ldexp_assign(shift).unwrap();
                x.im.neg_assign();
            }
        });
        return;
    }
    // Represent the length exactly in one limb. Padding the divisor to
    // the working precision would also widen every dividend.
    let bits = u64::from(data.len().ilog2()) + 1;
    let n = Float::from_int(&Int::from(data.len()), bits, Nearest);
    batches::<PAR, _>(data, 512, |_, part| {
        let mut scratch = FloatScratch::new();
        let mut result = Float::zero(w);
        for x in part {
            x.im.neg_assign();
            for v in [&mut x.re, &mut x.im] {
                scratch.div_into(&mut result, v, &n, Nearest).unwrap();
                core::mem::swap(v, &mut result);
            }
        }
    });
}

// Multiply by an already transformed kernel and transform back.
fn spectral_product<const PAR: bool, const CORRELATE: bool>(
    a: &mut [C],
    spectrum: Option<&[C]>,
    roots: &[C],
    w: u64,
) {
    radix_two::<PAR>(a, roots);
    // The inverse expects a conjugated spectrum. For correlation we
    // need conj(X * conj(Y)) = conj(X) * Y, so conjugate before the
    // product. With a shared input the product is real and nonnegative.
    batches::<PAR, _>(a, 512, |start, part| {
        let mut op = Butterfly::new(w);
        for (i, x) in (start..).zip(part) {
            if CORRELATE {
                let Some(y) = spectrum else {
                    op.power(x);
                    continue;
                };
                x.im.neg_assign();
                op.product(x, &y[i]);
            } else {
                op.product(x, spectrum.map_or(&*x, |s| &s[i]));
                op.temp.im.neg_assign();
            }
            core::mem::swap(x, &mut op.temp);
        }
    });
    radix_two::<PAR>(a, roots);
    finish_inverse::<PAR>(a, w);
}

struct Chirp {
    phase: Vec<C>,
    spectrum: Vec<C>,
    // For even lengths, transform even and odd samples separately with
    // the same half-length chirp. These roots recombine the two spectra
    // and also split packed real transforms.
    split: Vec<C>,
}

impl Chirp {
    fn new<const PAR: bool>(n: usize, m: usize, w: u64, roots: &[C]) -> Result<Self> {
        let even = n.is_multiple_of(2);
        let n = if even { n / 2 } else { n };
        let angle =
            Float::pi(w, Nearest).div(&Float::from_int(&Int::from(n), w, Nearest), w, Nearest);
        // Consecutive ratios of exp(-πi k²/n) differ by a fixed rotation.
        let (sin, cos) = angle.checked_sin_cos(w, Nearest)?;
        let mut ratio = C::new(cos, sin.neg());
        let mut split = Vec::new();
        if even {
            split.reserve_exact(n);
            split.push(one(w));
            // The first chirp ratio is also exp(-πi/n). Reflect across
            // the imaginary axis to avoid accumulating a full turn.
            for k in 1..n.div_ceil(2) {
                split.push(product(&split[k - 1], &ratio));
            }
            if n.is_multiple_of(2) {
                split.push(C::new(Float::zero(w), -one(w).re));
            }
            for k in (1..n.div_ceil(2)).rev() {
                split.push(C::new(split[k].re.neg(), split[k].im.clone()));
            }
        }
        let rotation = product(&ratio, &ratio);
        let mut phase = Vec::with_capacity(n);
        let mut spectrum = vec![zero(w); m];
        phase.push(one(w));
        spectrum[0] = one(w);
        for k in 1..n {
            let z = product(&phase[k - 1], &ratio);
            spectrum[k] = z.conj();
            spectrum[m - k] = spectrum[k].clone();
            phase.push(z);
            ratio = product(&ratio, &rotation);
        }
        radix_two::<PAR>(&mut spectrum, roots);
        Ok(Self {
            phase,
            spectrum,
            split,
        })
    }

    fn run<const PAR: bool>(&self, data: &mut [C], roots: &[C], buffer: &mut [C], w: u64) {
        debug_assert_eq!(self.phase.len(), data.len());
        debug_assert_eq!(self.spectrum.len(), buffer.len());
        // 2jk = j² + k² - (j-k)². Never reuse the old padding.
        let (signal, pad) = buffer.split_at_mut(data.len());
        pad.fill(zero(w));
        batches::<PAR, _>(signal, 512, |start, part| {
            let mut op = Butterfly::new(w);
            for (i, out) in (start..).zip(part) {
                op.product(&data[i], &self.phase[i]);
                core::mem::swap(out, &mut op.temp);
            }
        });
        spectral_product::<PAR, false>(buffer, Some(&self.spectrum), roots, w);
        batches::<PAR, _>(data, 512, |start, part| {
            let mut op = Butterfly::new(w);
            for (i, out) in (start..).zip(part) {
                op.product(&self.phase[i], &buffer[i]);
                core::mem::swap(out, &mut op.temp);
            }
        });
    }
}

/// Temporary storage for in-place Fourier transforms.
///
/// One workspace can serve successive transforms of different sizes. It
/// retains its largest buffer. Each concurrent transform needs its own
/// workspace. Arbitrary-precision arithmetic can still allocate.
#[derive(Default)]
pub struct FftWorkspace {
    buffer: Vec<C>,
}

impl FftWorkspace {
    /// Creates an empty workspace that grows on demand.
    pub const fn new() -> Self {
        Self { buffer: Vec::new() }
    }

    /// Current capacity in complex entries.
    pub fn capacity(&self) -> usize {
        self.buffer.capacity()
    }
}

// One independent line of a separable real or complex transform.
#[derive(Default)]
struct LineScratch {
    fft: FftWorkspace,
    column: Vec<C>,
    samples: Vec<Float>,
}

mod mixed;

enum Algorithm {
    RadixTwo,
    Mixed(mixed::Mixed),
    Bluestein(Chirp),
}

/// Reusable forward and inverse transforms at one length and output precision.
///
/// Roots of unity and any Bluestein phases and transformed convolution
/// kernel are computed once. A plan is immutable
/// and can be shared by multiple threads.
///
/// ```
/// use puremp::{Complex, FftPlan, Float, RoundingMode::Nearest};
/// let plan = FftPlan::new(3, 96)?;
/// let mut work = plan.workspace();
/// let z = Float::zero(96);
/// let mut data = vec![Complex::new(z.clone(), z); 3];
/// data[0].re = Float::from_f64(1.0, 96, Nearest);
/// plan.fft_in_place(&mut data, &mut work)?;
/// assert!(data.iter().all(|x| x.re.to_f64() == 1.0));
/// plan.ifft_in_place(&mut data, &mut work)?;
/// # Ok::<(), puremp::Error>(())
/// ```
pub struct FftPlan {
    len: usize,
    precision: u64,
    working: u64,
    roots: Vec<C>,
    algorithm: Algorithm,
}

impl FftPlan {
    /// Precomputes a plan using O(len) complex entries. Zero length is valid.
    /// Precision and workspace errors are as for [`fft`].
    pub fn new(len: usize, precision: u64) -> Result<Self> {
        Self::build::<false>(len, precision)
    }

    /// As [`Self::new`], using parallel butterflies for the transformed
    /// chirp kernel when Bluestein is needed. Either plan supports
    /// both serial and parallel execution.
    #[cfg(feature = "parallel")]
    pub fn new_parallel(len: usize, precision: u64) -> Result<Self> {
        Self::build::<true>(len, precision)
    }

    fn build<const PAR: bool>(len: usize, precision: u64) -> Result<Self> {
        let working = working_precision(precision, len)?;
        Self::build_at::<PAR>(len, precision, working)
    }

    // Both axes of a matrix transform share the same guard precision.
    fn build_at<const PAR: bool>(len: usize, precision: u64, working: u64) -> Result<Self> {
        padded_length(len)?;
        let (algorithm, roots) = if len == 0 || len.is_power_of_two() {
            (
                Algorithm::RadixTwo,
                if len <= 2 {
                    Vec::new()
                } else {
                    roots(len, working)
                },
            )
        } else if let Some((mixed, roots)) = mixed::Mixed::new::<PAR>(len, working)? {
            (Algorithm::Mixed(mixed), roots)
        } else {
            // Even lengths share a half-length kernel between both halves.
            let m = padded_length(len.checked_add(len - 1).ok_or(Error::Overflow)?)?;
            let period = if len.is_multiple_of(2) { m / 2 } else { m };
            let roots = roots(period, working);
            let chirp = Chirp::new::<PAR>(len, period, working, &roots)?;
            (Algorithm::Bluestein(chirp), roots)
        };
        Ok(Self {
            len,
            precision,
            working,
            roots,
            algorithm,
        })
    }

    // The type-I sine and type-II midpoint transforms use successive
    // half-angles of the initial FFT rotation. An odd Bluestein plan
    // already has exp(-πi/n) as its first chirp phase.
    fn half_root(&self) -> C {
        debug_assert!(self.len > 2);
        let root = match &self.algorithm {
            Algorithm::RadixTwo => &self.roots[1],
            Algorithm::Mixed(mixed) => &mixed.phases[1],
            Algorithm::Bluestein(c) if c.split.is_empty() => return c.phase[1].clone(),
            Algorithm::Bluestein(c) => &c.split[1],
        };
        half_angle(root, self.working)
    }

    /// Number of input and output samples.
    pub fn len(&self) -> usize {
        self.len
    }

    /// Whether this plan transforms an empty slice.
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Precision in bits of each output component.
    pub fn precision(&self) -> u64 {
        self.precision
    }

    /// Temporary complex entries for in-place complex transforms.
    /// Radix-two plans require none, mixed-radix plans use the sample
    /// count and Bluestein plans use the padded convolution length.
    /// At even lengths the real forward transform uses half this many
    /// entries. The real inverse also stores half the input signal length.
    pub fn workspace_len(&self) -> usize {
        match &self.algorithm {
            Algorithm::RadixTwo => 0,
            Algorithm::Mixed(_) => self.len,
            Algorithm::Bluestein(c) if !c.split.is_empty() => 2 * c.spectrum.len(),
            Algorithm::Bluestein(c) => c.spectrum.len(),
        }
    }

    // A packed real transform needs only half the complex scratch.
    fn forward_with_work<const PAR: bool>(&self, data: &mut [C], work: &mut FftWorkspace) {
        let mut size = self.workspace_len();
        if data.len() != self.len {
            size /= 2;
        }
        if size != 0 {
            let w = self.working;
            if work.buffer.first().is_some_and(|z| z.re.precision() != w) {
                work.buffer.clear();
            }
            work.buffer.resize(size, zero(w));
        }
        self.forward_stage::<PAR>(data, &mut work.buffer);
    }

    /// Creates scratch storage sized for this plan.
    pub fn workspace(&self) -> FftWorkspace {
        FftWorkspace {
            buffer: Vec::with_capacity(self.workspace_len()),
        }
    }

    fn check(&self, input: &[C]) -> Result<()> {
        if input.len() != self.len {
            return Err(Error::Domain);
        }
        validate(input)
    }

    fn prepare(&self, v: &C, inverse: bool) -> C {
        let mut z = rounded(v, self.working);
        if inverse {
            z.im.neg_assign();
        }
        z
    }

    // The caller supplies the packed or full signal and the scratch it
    // needs. Sine transforms keep both in one reusable complex buffer.
    fn forward_stage<const PAR: bool>(&self, data: &mut [C], buffer: &mut [C]) {
        match &self.algorithm {
            Algorithm::RadixTwo => radix_two::<PAR>(data, &self.roots),
            Algorithm::Mixed(mixed) => mixed.run::<PAR>(data, &self.roots, buffer),
            Algorithm::Bluestein(c) => {
                let n = c.phase.len();
                if data.len() == n {
                    // Either a packed real transform or an odd length.
                    c.run::<PAR>(data, &self.roots, buffer, self.working);
                    return;
                }
                // Use the start of the two convolution buffers for the
                // even/odd permutation, then transform each half.
                let (left, right) = buffer.split_at_mut(n);
                for (j, [a, b]) in data.as_chunks_mut::<2>().0.iter_mut().enumerate() {
                    core::mem::swap(&mut left[j], a);
                    core::mem::swap(&mut right[j], b);
                }
                data.swap_with_slice(&mut buffer[..2 * n]);
                let (even, odd) = data.split_at_mut(n);
                let (a, b) = buffer.split_at_mut(c.spectrum.len());
                c.run::<PAR>(even, &self.roots, a, self.working);
                c.run::<PAR>(odd, &self.roots, b, self.working);
                Butterfly::new(self.working).apply(even, odd, &c.split, 1, 0);
            }
        }
    }

    fn execute<const PAR: bool>(&self, data: &mut [C], work: &mut FftWorkspace, inverse: bool) {
        if self.is_empty() {
            return;
        }
        let w = self.working;
        self.forward_with_work::<PAR>(data, work);
        if inverse {
            finish_inverse::<PAR>(data, w);
        }
        if self.precision != w {
            for z in data {
                round_output(z, self.precision);
            }
        }
    }

    fn in_place<const PAR: bool>(
        &self,
        data: &mut [C],
        work: &mut FftWorkspace,
        inverse: bool,
    ) -> Result<()> {
        self.check(data)?;
        for z in data.iter_mut() {
            *z = self.prepare(z, inverse);
        }
        self.execute::<PAR>(data, work, inverse);
        Ok(())
    }

    /// Forward transform. Errors leave the input unchanged. A mismatched
    /// length or a nonfinite component yields [`Error::Domain`].
    pub fn fft_in_place(&self, data: &mut [C], work: &mut FftWorkspace) -> Result<()> {
        self.in_place::<false>(data, work, false)
    }

    /// Normalized inverse transform. Validation is as for [`Self::fft_in_place`].
    pub fn ifft_in_place(&self, data: &mut [C], work: &mut FftWorkspace) -> Result<()> {
        self.in_place::<false>(data, work, true)
    }

    /// Allocates a new vector containing the forward transform.
    pub fn fft(&self, input: &[C]) -> Result<Vec<C>> {
        self.check(input)?;
        Ok(self.transform::<false>(input, false))
    }

    /// Allocates a new vector containing the normalized inverse transform.
    pub fn ifft(&self, input: &[C]) -> Result<Vec<C>> {
        self.check(input)?;
        Ok(self.transform::<false>(input, true))
    }

    /// Parallel forward transform. The plan, working precision, butterflies
    /// and rounding sequence match [`Self::fft`].
    #[cfg(feature = "parallel")]
    pub fn fft_parallel(&self, input: &[C]) -> Result<Vec<C>> {
        self.check(input)?;
        Ok(self.transform::<true>(input, false))
    }

    /// Parallel normalized inverse transform.
    #[cfg(feature = "parallel")]
    pub fn ifft_parallel(&self, input: &[C]) -> Result<Vec<C>> {
        self.check(input)?;
        Ok(self.transform::<true>(input, true))
    }

    /// Parallel [`Self::fft_in_place`] with caller-owned scratch.
    #[cfg(feature = "parallel")]
    pub fn fft_in_place_parallel(&self, data: &mut [C], work: &mut FftWorkspace) -> Result<()> {
        self.in_place::<true>(data, work, false)
    }

    /// Parallel [`Self::ifft_in_place`] with caller-owned scratch.
    #[cfg(feature = "parallel")]
    pub fn ifft_in_place_parallel(&self, data: &mut [C], work: &mut FftWorkspace) -> Result<()> {
        self.in_place::<true>(data, work, true)
    }

    fn transform<const PAR: bool>(&self, input: &[C], inverse: bool) -> Vec<C> {
        let mut data: Vec<_> = input.iter().map(|x| self.prepare(x, inverse)).collect();
        self.execute::<PAR>(&mut data, &mut self.workspace(), inverse);
        data
    }
}

fn transform(input: &[C], precision: u64, inverse: bool) -> Result<Vec<C>> {
    validate(input)?;
    Ok(FftPlan::new(input.len(), precision)?.transform::<false>(input, inverse))
}

/// Computes `X[k] = Σ x[j] exp(-2πi jk/n)` at any input length.
/// An empty slice transforms to an empty vector. Returns [`Error::Domain`]
/// for nonfinite input or zero precision, and [`Error::Overflow`] for
/// unrepresentable workspace dimensions or precision. Transform setup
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

/// Parallel [`fft`]. For repeated transforms reuse a [`FftPlan`].
#[cfg(feature = "parallel")]
pub fn fft_parallel(input: &[C], precision: u64) -> Result<Vec<C>> {
    validate(input)?;
    Ok(FftPlan::new_parallel(input.len(), precision)?.transform::<true>(input, false))
}

/// Parallel [`ifft`]. See [`fft_parallel`].
#[cfg(feature = "parallel")]
pub fn ifft_parallel(input: &[C], precision: u64) -> Result<Vec<C>> {
    validate(input)?;
    Ok(FftPlan::new_parallel(input.len(), precision)?.transform::<true>(input, true))
}

/// Computes the linear convolution `c[k] = Σ a[j] b[k-j]`, with samples
/// outside the inputs treated as zero. For two nonempty inputs the output
/// has length `a.len() + b.len() - 1`. Otherwise it is empty. Short
/// products use exact sums with one rounding per output component.
/// Longer products use a padded FFT. Passing the same slice twice
/// reuses its spectrum.
/// Errors are as for [`fft`].
pub fn convolve(
    a: &[Complex<Float>],
    b: &[Complex<Float>],
    precision: u64,
) -> Result<Vec<Complex<Float>>> {
    convolution::<false>(a, b, precision)
}

/// Parallel [`convolve`] for complex sequences.
#[cfg(feature = "parallel")]
pub fn convolve_parallel(a: &[C], b: &[C], precision: u64) -> Result<Vec<C>> {
    convolution::<true>(a, b, precision)
}

#[cfg(feature = "matrix")]
mod two_dimensional;
#[cfg(feature = "matrix")]
pub use two_dimensional::{
    Dct2Plan, DstI2Plan, Fft2Plan, Fft2Workspace, dct2, dst_i2, dst_ii2, fft2, idct2, idst_i2,
    idst_ii2, ifft2, irfft2, rfft2,
};
#[cfg(all(feature = "matrix", feature = "parallel"))]
pub use two_dimensional::{
    dct2_parallel, dst_i2_parallel, dst_ii2_parallel, fft2_parallel, idct2_parallel,
    idst_i2_parallel, idst_ii2_parallel, ifft2_parallel, irfft2_parallel, rfft2_parallel,
};

mod sine;
pub use sine::{DstIPlan, dst_i, idst_i};
#[cfg(feature = "parallel")]
pub use sine::{dst_i_parallel, idst_i_parallel};

mod cosine;
pub use cosine::{DctPlan, dct, dst_ii, idct, idst_ii};
#[cfg(feature = "parallel")]
pub use cosine::{dct_parallel, dst_ii_parallel, idct_parallel, idst_ii_parallel};

mod signal;
use signal::complex_product as convolution;
#[cfg(feature = "poly")]
use signal::real_product;
pub use signal::{
    RealConvolutionPlan, RealFilterStream, autocorrelate, autocorrelate_real, convolve_real,
    correlate, correlate_real,
};
#[cfg(feature = "parallel")]
pub use signal::{
    autocorrelate_parallel, autocorrelate_real_parallel, convolve_real_parallel,
    correlate_parallel, correlate_real_parallel,
};

mod periodic;
pub use periodic::{
    FourierResampler, SignalWorkspace, analytic_signal, hilbert_transform, resample_real,
};
#[cfg(feature = "parallel")]
pub use periodic::{analytic_signal_parallel, hilbert_transform_parallel, resample_real_parallel};

mod real;
pub use real::{irfft, rfft};
#[cfg(feature = "parallel")]
pub use real::{irfft_parallel, rfft_parallel};

#[cfg(feature = "poly")]
mod polynomial;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn inverse_scaling_matches_full_precision_division() {
        for w in [32, 64, 65, 160, 512] {
            let values = [
                Float::zero(w),
                Float::neg_zero(w),
                Float::from_f64(1.5, w, Nearest).next_up(),
                Float::from_f64(-1., w, Nearest).ldexp(-5000),
                Float::from_f64(0.75, w, Nearest).ldexp(5000),
            ];
            for n in [3, 5, 12, 75, 257] {
                let denominator = Float::from_int(&Int::from(n), w, Nearest);
                let mut x: Vec<_> = (0..n)
                    .map(|i| C::new(values[i % 5].clone(), values[(3 * i + 2) % 5].clone()))
                    .collect();
                let original = x.clone();
                finish_inverse::<false>(&mut x, w);
                for (result, input) in x.iter().zip(original) {
                    let re = input.re.div(&denominator, w, Nearest);
                    let im = input.im.neg().div(&denominator, w, Nearest);
                    assert_eq!(result.re, re);
                    assert_eq!(result.im, im);
                    assert_eq!(result.re.is_sign_negative(), re.is_sign_negative());
                    assert_eq!(result.im.is_sign_negative(), im.is_sign_negative());
                }
            }
        }
    }

    #[test]
    fn scratch_matches_generic_butterflies_including_signed_zeros() {
        for w in [32, 64, 65, 176, 512] {
            let roots = roots(16, w);
            let mut op = Butterfly::new(w);
            let x = Float::from_f64(1.5, w, Nearest);
            let values = [
                Float::zero(w),
                Float::neg_zero(w),
                x.clone(),
                x.neg(),
                x.ldexp(-4096),
            ];
            for re in &values {
                for im in &values {
                    let input = C::new(re.clone(), im.clone());
                    let mut left = vec![input.clone(); roots.len()];
                    let mut right = left.clone();
                    op.apply(&mut left, &mut right, &roots, 1, 0);
                    for (k, root) in roots.iter().enumerate() {
                        let b = if k == 0 {
                            input.clone()
                        } else {
                            input.mul(root)
                        };
                        for (actual, expected) in
                            [(&left[k], input.add(&b)), (&right[k], input.sub(&b))]
                        {
                            assert_eq!(actual, &expected);
                            assert_eq!(
                                actual.re.is_sign_negative(),
                                expected.re.is_sign_negative()
                            );
                            assert_eq!(
                                actual.im.is_sign_negative(),
                                expected.im.is_sign_negative()
                            );
                        }
                    }
                }
            }
        }
    }
}
