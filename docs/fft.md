# Fourier, cosine and sine transforms

The `fft` feature provides arbitrary-length transforms over `Float` and
`Complex<Float>`. It works with `no_std` and an allocator. For a single
transform, use a free function. For repeated transforms at the same
length and precision, a plan saves the cost of generating the roots and
any Bluestein convolution kernel. For the bindings, see
[C examples](../tests/ffi_fourier.c), the [Python guide](../python/FFT.md)
and the [WebAssembly API](../wasm/README.md#fourier-transforms).

| Input | Forward | Normalized inverse | Plan |
| --- | --- | --- | --- |
| Complex samples | `fft` | `ifft` | `FftPlan` |
| Real samples | `rfft` | `irfft` | `FftPlan` |
| Real samples in a cosine basis | `dct` | `idct` | `DctPlan` |
| Interior samples in a sine basis | `dst_i` | `idst_i` | `DstIPlan` |
| Midpoint samples in a sine basis | `dst_ii` | `idst_ii` | `DctPlan` |
| Complex matrix entries with `matrix` | `fft2` | `ifft2` | `Fft2Plan` |
| Real matrix entries with `matrix` | `rfft2` | `irfft2` | `Fft2Plan` |
| Cosine coefficients of real matrices with `matrix` | `dct2` | `idct2` | `Dct2Plan` |
| Interior grid in a sine basis with `matrix` | `dst_i2` | `idst_i2` | `DstI2Plan` |
| Midpoint grid in a sine basis with `matrix` | `dst_ii2` | `idst_ii2` | `Dct2Plan` |

Each one-dimensional transform takes O(*n* log *n*) arithmetic operations
and O(*n*) space. Empty inputs produce empty outputs. A length with prime factors
up to 31 uses those radices directly. For example, a 1,536-point
FFT uses three 512-point transforms and one radix-three stage. The
complex workspace has 1,536 entries. Powers of two need no complex
workspace. A 143-point FFT combines 11-point and 13-point
transforms with 143 complex entries of workspace. Each odd radix
combines paired sums and differences to compute two frequencies at once.

At even lengths the real FFT and both type-II transforms pack adjacent
samples into a half-length transform. For lengths with prime factors
above 31, Bluestein's algorithm transforms each sequence of length
*m* by a convolution padded to the next power of two at least 2*m* − 1.
When the workspace can hold a smaller convolution and the total
padded length does not grow, the plan factors out small radices and
reuses one Bluestein kernel. For example, a 296-point transform runs
eight 37-point transforms with one 128-point kernel, then combines
them in three radix-two stages. Packing a real input halves the number
of inner transforms and removes the last stage.

Otherwise, an odd-length transform uses one sequence and an even-length
complex transform uses two half-length sequences with the same kernel.
A 514-point real FFT uses just one 257-point sequence with a 1,024-point
convolution. For small prime lengths, Bluestein setup and padding
can make a direct transform with precomputed
coefficients faster. Benchmark at the lengths and precisions you use.

## Real spectra

The forward Fourier transform uses the negative sign in the exponent.
The inverse uses the positive sign and divides by the sample count.
For real samples, the negative frequencies are complex conjugates of
the positive frequencies. `rfft` returns just the bins at indices 0
through floor(*n*/2) for *n* positive. Bin zero holds the sum of the
samples. It must be real, as must the last bin for even lengths, the
Nyquist frequency.

Store the sample count alongside the bins. For example, both four and
five samples produce three bins. Use `irfft(&bins, n, precision)` or
a plan with the original length to reconstruct the signal.

```rust
use puremp::{FftPlan, Float, RoundingMode::Nearest};

let plan = FftPlan::new(4, 128)?;
let mut work = plan.workspace();
let (mut bins, mut samples) = (Vec::new(), Vec::new());
for amplitude in [1., 2.] {
    let x = [amplitude, 0., -amplitude, 0.].map(|v| Float::from_f64(v, 128, Nearest));
    plan.rfft_into(&x, &mut bins, &mut work)?;
    assert_eq!(bins.len(), 3);
    assert_eq!(bins[1].re.to_f64(), 2. * amplitude);
    plan.irfft_into(&bins, &mut samples, &mut work)?;
    assert_eq!(samples, x);
}
# Ok::<(), puremp::Error>(())
```

The `_into` methods resize the output vector on success and leave it
unchanged on validation errors. Complex signals can use
`fft_in_place` and `ifft_in_place` with the same workspace. Plans
are immutable, so concurrent operations can share a plan with separate
workspaces.

## Two-dimensional transforms

With `matrix` enabled, `fft2` transforms the rows and columns of a
`Matrix<Complex<Float>>`, keeping guard bits between passes. Output
entry `(u, v)` represents frequency *u* along the row index and *v*
along the column index. Entry `(0, 0)` holds the sum of all entries.
The inverse divides by the total number of entries. Both directions
preserve the matrix shape, including empty dimensions.

```rust
use puremp::{Complex, Float, Matrix, RoundingMode::Nearest, fft::Fft2Plan};

let plan = Fft2Plan::new(2, 4, 96)?;
let mut work = plan.workspace();
let z = |x| Complex::new(Float::from_f64(x, 96, Nearest), Float::zero(96));
let mut data = Matrix::new(2, 4, [1., 2., 3., 4., 5., 6., 7., 8.].map(z).to_vec());
plan.fft2_in_place(&mut data, &mut work)?;
assert_eq!(data.get(0, 0), &z(36.));
assert_eq!(data.get(1, 0), &z(-16.));
plan.ifft2_in_place(&mut data, &mut work)?;
assert_eq!(data.get(1, 3), &z(8.));
# Ok::<(), puremp::Error>(())
```

Serial execution uses one column buffer and one reusable workspace for
both axes. Parallel execution distributes rows and then groups of columns
across workers. Each worker retains its own scratch space in the supplied
`Fft2Workspace`.

### Real matrices

`rfft2` stores all rows and the nonnegative frequencies of the last
axis. An *m* × *n* real matrix yields *m* rows and floor(*n*/2) + 1
complex columns for positive *n*. A zero width stays zero. Keep the
original width for `irfft2(&bins, width, precision)`, or reuse the plan.

When editing the spectrum, preserve the symmetry
`X[u,v] = conj(X[−u mod m, −v mod n])`. Column zero and the last column
for even widths each contain both members of every conjugate pair.
For example, in a five-row matrix, entries in rows 1 and 4 of column
zero must be conjugates. Row zero and the middle row for even heights
must be real in these columns. The inverse checks these conditions
exactly. The remaining stored columns can be edited freely.

```rust
use puremp::{Complex, Fft2Plan, Float, Matrix, RoundingMode::Nearest};

let plan = Fft2Plan::new(2, 4, 96)?;
let mut work = plan.workspace();
let x = Matrix::new(2, 4, (1..=8).map(|i| Float::from_f64(i as f64, 96, Nearest)).collect());
let zero = Float::zero(96);
let mut bins = Matrix::filled(Complex::new(zero.clone(), zero.clone()), 2, plan.spectrum_cols());
let mut restored = Matrix::filled(zero, 2, 4);
plan.rfft2_into(&x, &mut bins, &mut work)?;
plan.irfft2_into(&bins, &mut restored, &mut work)?;
assert_eq!(restored, x);
# Ok::<(), puremp::Error>(())
```

Supply output matrices of the indicated shapes. Validation errors leave
the output unchanged. During reconstruction, the intermediate row spectra
fit into the real output storage. Each worker needs only line buffers
and one-dimensional transform scratch space.

## Periodic signals

`hilbert_transform(&x, p)` shifts a cosine below the Nyquist frequency
to a sine. It removes the mean and, for even lengths, the alternating
component. `analytic_signal(&x, p)` returns the original signal as the
real part and its Hilbert transform as the imaginary part. Both use the
packed real FFT at even lengths. `FftPlan` provides the same operations.

`resample_real(&x, m, p)` evaluates a periodic signal on a new grid of
*m* equally spaced samples. Both grids start at the same time. Omit
the repeated endpoint from the input. Upsampling preserves values at
shared grid points and splits a lone Nyquist coefficient into two
equal halves. Downsampling removes frequencies above the new Nyquist
limit and combines the conjugate pair at the limit. A target length
of one keeps just the mean.

The periodic extension matters. If the two ends of your record do
not meet smoothly, a Fourier interpolant can oscillate near the join.

For repeated calls, reuse the two transforms in a `FourierResampler`
and the buffers in a `SignalWorkspace`.

```rust
use puremp::{Float, FourierResampler, RoundingMode::Nearest, SignalWorkspace};

let f = |x| Float::from_f64(x, 96, Nearest);
let x = [1., -1., 1., -1.].map(f);
let plan = FourierResampler::new(4, 8, 96)?;
let mut work = SignalWorkspace::new();
let mut y = Vec::new();
plan.resample_into(&x, &mut y, &mut work)?;
assert_eq!(y, [1., 0., -1., 0., 1., 0., -1., 0.].map(f));
# Ok::<(), puremp::Error>(())
```

The same workspace can serve `FftPlan::hilbert_transform_into`.
With `parallel`, the `_parallel` variants preserve serial rounding.

## Convolution and correlation

`convolve_real` returns the linear convolution. For nonempty inputs the result has
length `a.len() + b.len() - 1`.

`correlate_real` sums `a[j + lag] * b[j]` over the overlapping samples
at each lag. The output begins at lag `-(b.len() - 1)` and ends at
`a.len() - 1`. Index `b.len() - 1` holds the zero-lag result.
`autocorrelate_real` computes just the nonnegative lags. At lag zero
it returns the signal energy. All three operations
return an empty vector if either input is empty.

For short products these functions sum each output sample with a
single rounding using `FloatScratch::dot_into`. For larger products
they use zero-padded real FFTs. Passing the same slice twice lets
the FFT path reuse the forward spectrum. With a long signal and a
shorter kernel, the FFT path can process overlapping blocks.

```rust
use puremp::{Float, RoundingMode::Nearest, autocorrelate_real, convolve_real, correlate_real};

let sample = |v| Float::from_f64(v, 96, Nearest);
let a = [1., 2., 3.].map(sample);
let b = [4., 5.].map(sample);
assert_eq!(convolve_real(&a, &b, 96)?, [4., 13., 22., 15.].map(sample));
assert_eq!(correlate_real(&a, &b, 96)?, [5., 14., 23., 12.].map(sample));
assert_eq!(autocorrelate_real(&a, 96)?, [14., 8., 3.].map(sample));
# Ok::<(), puremp::Error>(())
```

### Complex signals

Use `convolve`, `correlate` and `autocorrelate` for `Complex<Float>`
samples. Lag order and lengths follow the real operations. Complex
correlation conjugates the **second** argument, so the value at lag ℓ
is Σ a[j + ℓ] conj(b[j]). For autocorrelation the zero lag is real
and the negative lags are conjugates of the positive lags.

Short windows accumulate the exact real and imaginary terms and round
once per component. Longer products use a padded FFT. Autocorrelation
needs just one forward transform, followed by an inverse transform
of the squared magnitudes. All three functions have `_parallel` forms.

### Repeated filtering

`RealConvolutionPlan::new(&kernel, precision)` prepares a fixed kernel
for any number of complete signals of different lengths. It stores the
coefficients in both directions for direct sums or precomputes the
kernel spectrum and roots for an overlap-save FFT. Each call treats the
signal as zero outside its own bounds. It includes the filter's tail in
the output and keeps no samples for the next call.

```rust
use puremp::{Float, RoundingMode::Nearest, fft::RealConvolutionPlan};

let sample = |v| Float::from_f64(v, 96, Nearest);
let kernel = [1., -1.].map(sample);
let plan = RealConvolutionPlan::with_fft_len(&kernel, 4, 96)?;
assert_eq!(plan.block_len(), 3);
let mut work = plan.workspace();
let mut y = Vec::new();
for x in [[1., 2., 3., 4.], [0., 0., 1., 0.]] {
    let input = x.map(sample);
    plan.convolve_into(&input, &mut y, &mut work)?;
    assert_eq!(y.len(), 5);
    assert_eq!(y[1], sample(x[1] - x[0]));
    plan.correlate_into(&input, &mut y, &mut work)?;
    assert_eq!(y[1], sample(x[0] - x[1]));
}
# Ok::<(), puremp::Error>(())
```

To set the FFT length *N* explicitly, choose a power of two at least
two and at least the nonzero kernel length *m*. Each full block yields
*N* − *m* + 1 output samples. Serial execution reuses *N*/2 complex
entries, independent of signal length. When the complete result fits
in *N* samples, one block suffices. Changing the block size can change
roundoff. The `_parallel` methods use the same arithmetic as the serial
plan, with one scratch block per active worker.

### Streaming a signal

Call `plan.convolution_stream()` or `plan.correlation_stream()` and pass
successive chunks to `stream.push(chunk, &mut out)`. Each call **appends**
samples. You can drain `out` between calls. End the signal with
`stream.finish(&mut out)` to include the filter tail and reset the stream.
Call `reset()` to discard the signal instead. Several streams can share
one plan.

```rust
use puremp::{Float, RealConvolutionPlan, RoundingMode::Nearest};

let f = |x| Float::from_f64(x, 96, Nearest);
let plan = RealConvolutionPlan::new(&[1., -1.].map(f), 96)?;
let mut filter = plan.convolution_stream();
let mut out = Vec::new();
filter.push(&[2., 5.].map(f), &mut out)?;
filter.push(&[4.].map(f), &mut out)?;
filter.finish(&mut out)?;
assert_eq!(out, [2., 3., -1., -4.].map(f));
# Ok::<(), puremp::Error>(())
```

A direct plan emits one output per input immediately. The FFT path keeps
up to *m* − 1 previous samples and at most one pending block. It can
defer the first full block until another sample arrives to preserve the
short-signal alignment. `pending_len()` counts inputs waiting for a block.
Any chunking, including a mix of serial and parallel calls, gives the
same output as the whole-signal plan.

## Cosine coefficients

The type-II discrete cosine transform uses the unscaled sum
`C[k] = Σ x[j] cos(π (j + ½) k / n)` over all samples. The normalized
type-III inverse computes `(C[0] + 2 Σ C[k] cos(π (j + ½) k / n)) / n`
at sample *j*, summing over *k* from 1 through *n* − 1.

Keeping only the first coefficient reconstructs the mean.

```rust
use puremp::{Float, RoundingMode::Nearest, fft::DctPlan};

let plan = DctPlan::new(4, 96)?;
let x = [2., 0., 4., 6.].map(|v| Float::from_f64(v, 96, Nearest));
let mut c = plan.dct(&x)?;
assert_eq!(c[0].to_f64(), 12.);
c[1..].fill(Float::zero(96));
let mean = plan.idct(&c)?;
assert!(mean.iter().all(|v| v.to_f64() == 3.));
# Ok::<(), puremp::Error>(())
```

### Two-dimensional cosine transforms

With `matrix` enabled, `dct2` applies the type-II transform on each axis
of a real matrix. The coefficient at `(0, 0)` holds the sum of all samples.
Both directions preserve the full shape. The inverse `idct2` applies
the normalized type-III transform on each axis. Guard bits carry through
both passes. A `Dct2Plan` and an `Fft2Plan` can share an `Fft2Workspace`
across successive transforms.

```rust
use puremp::{Dct2Plan, Float, Matrix, RoundingMode::Nearest};

let plan = Dct2Plan::new(2, 4, 96)?;
let mut work = plan.workspace();
let mut x = Matrix::new(2, 4, (1..=8).map(|i| Float::from_f64(i as f64, 96, Nearest)).collect());
plan.dct2_in_place(&mut x, &mut work)?;
assert_eq!(x.get(0, 0).to_f64(), 36.);
// Keep just the horizontal and vertical DC component.
x.as_mut_slice()[1..].fill(Float::zero(96));
plan.idct2_in_place(&mut x, &mut work)?;
assert!(x.as_slice().iter().all(|v| v.to_f64() == 4.5));
# Ok::<(), puremp::Error>(())
```

## Sine coefficients on an interior grid

Use a type-I discrete sine transform (DST-I) for samples at the *n*
interior points of a uniform grid with zero values at both boundaries.
Omit the two boundary values from the input. On the unit interval,
sample `j` lies at `(j + 1)/(n + 1)` for indices starting at zero.
The forward coefficient at index `k` is
`Σ x[j] sin(π (j + 1)(k + 1)/(n + 1))`. The first coefficient
represents one half-wave across the interval. The inverse uses the
same sum multiplied by `2/(n + 1)`.

```rust
use puremp::{Float, RoundingMode::Nearest, fft::DstIPlan};

let f = |x| Float::from_f64(x, 128, Nearest);
let plan = DstIPlan::new(3, 128)?;
let mut work = plan.workspace();
let mut values = [1., 0., -1.].map(f);
plan.dst_i_in_place(&mut values, &mut work)?;
assert_eq!(values, [0., 2., 0.].map(f));
plan.idst_i_in_place(&mut values, &mut work)?;
assert_eq!(values, [1., 0., -1.].map(f));
# Ok::<(), puremp::Error>(())
```

The plan combines mirrored pairs into a single real FFT of length
*n* + 1. For example, a grid of 1,023 interior points uses a
1,024-point real FFT. Both directions reuse `FftWorkspace`.

With `matrix`, `dst_i2` applies the transform to both axes of a
rectangular interior grid. For *m* rows and *n* columns the inverse
`idst_i2` includes a factor of `4/((m + 1)(n + 1))`. A `DstI2Plan`
retains guard bits between axes and shares the `Fft2Workspace` type
with the Fourier and cosine transforms.

## Sine coefficients on a midpoint grid

Use the type-II sine transform `dst_ii` when samples lie at
`(j + ½)/n` on the unit interval. Coefficient `k` is
`Σ x[j] sin(π (j + ½)(k + 1)/n)`. The last mode alternates between
+1 and −1. The normalized type-III inverse `idst_ii` weights that mode
by 1/*n* and all earlier modes by 2/*n*.

```rust
use puremp::{DctPlan, Float, RoundingMode::Nearest};

let f = |x| Float::from_f64(x, 96, Nearest);
let plan = DctPlan::new(4, 96)?;
let x = [1., -1., 1., -1.].map(f);
let modes = plan.dst_ii(&x)?;
assert_eq!(modes, [0., 0., 0., 4.].map(f));
assert_eq!(plan.idst_ii(&modes)?, x);
# Ok::<(), puremp::Error>(())
```

The midpoint sine basis follows from the cosine basis by negating
odd-indexed samples and reversing coefficient order. Both bases share
the phases of `DctPlan` and `Dct2Plan`. With `matrix`, use `dst_ii2`
and `idst_ii2` for a rectangular grid. Their in-place methods use the
same `Fft2Workspace` as the cosine transforms.

## Chebyshev interpolation

Enable both `numerics` and `fft` to approximate a smooth function on a
closed interval. `ChebyshevSeries::interpolate` calls the function at
*n* interior points in ascending order. A DCT-II of the reversed samples
gives the coefficients after scaling by 1/*n* for the constant and
2/*n* for all higher terms. The resulting polynomial has degree at most
*n* − 1.

```rust
use puremp::{ChebyshevSeries, Float, RoundingMode::Nearest};

let f = |v| Float::from_f64(v, 128, Nearest);
let p = ChebyshevSeries::interpolate(32, &f(-1.), &f(1.), 128,
    |x| x.checked_exp(x.precision(), Nearest))?;
let tolerance = f(1.).ldexp(-110);
assert!((p.eval(&f(0.))? - f(1.)).abs() < tolerance);
assert!((p.derivative()?.eval(&f(0.))? - f(1.)).abs() < tolerance);
let exact = f(1.).exp(128, Nearest) - f(-1.).exp(128, Nearest);
assert!((p.integral()? - exact).abs() < tolerance);
# Ok::<(), puremp::Error>(())
```

Alternatively, `interpolate_lobatto` includes both endpoints. The
type-I cosine transform here uses the real FFT of the even extension
of length 2(*n* − 1). Both methods store the constant coefficient in
full. Use `from_coefficients` for a known polynomial in the basis
T₀(t), T₁(t), … with t = (2x − a − b)/(b − a).

Inside the interval `eval` uses Clenshaw's recurrence. At the endpoints
it sums the coefficients with the signs given by Tₖ(±1) = (±1)ᵏ.
The derivative and antiderivative use the original coordinate x.
`antiderivative(&c)` chooses the constant so the value at the left
endpoint is c, up to rounding. `integral()` gives the ordinary integral
over the entire interval. For a short subinterval use
`integral_between(&u, &v)`. It multiplies a divided difference by the
original width v − u, avoiding subtraction of two nearby primitive values.

### Reusing a grid

Build a `ChebyshevPlan` when working with several functions on the same
interval. Choose `new` for interior nodes or `lobatto` to include the
endpoints. Both accept samples in **ascending** order. The following
example recovers slopes at all nine nodes and integrates x² on [0, 3].

```rust
use puremp::{ChebyshevPlan, Float, RoundingMode::Nearest};

let f = |v| Float::from_f64(v, 128, Nearest);
let grid = ChebyshevPlan::lobatto(9, &f(0.), &f(3.), 128)?;
let samples: Vec<_> = grid.nodes().iter().map(|x| x * x).collect();
let s = grid.interpolate_values(&samples)?;
let slopes = grid.values(&s.derivative()?)?;
assert_eq!(slopes[4], f(3.));
assert_eq!(s.integral_between(&f(1.), &f(2.))?, f(7.) / f(3.));
let weights = grid.quadrature_weights()?;
assert_eq!(Float::checked_dot(&weights, &samples, 128, Nearest)?, f(9.));
# Ok::<(), puremp::Error>(())
```

The weights implement Fejér's first rule on interior nodes and
Clenshaw–Curtis quadrature on the endpoint grid. They include the
interval scale. `values` evaluates a series with up to *n* coefficients
on all *n* nodes in O(*n* log *n*) time. For an unknown degree,
[adaptive interpolation](numerics.md#chebyshev-approximation) refines
nested Lobatto grids and reuses samples.

## Precision and parallelism

Specify a positive output precision in bits per component. Inputs must
be finite. The transforms use guard bits and round to nearest.
Cancellation can still leave small absolute errors in bins whose true
value is near zero. Use a tolerance based on the signal scale and repeat
at higher precision to check sensitive results.

Enable `parallel` for the `_parallel` variants. They preserve the serial
rounding order. Either a serial or parallel plan constructor works with
both execution modes. See [parallel execution](parallel.md) for worker
limits and pool configuration.
