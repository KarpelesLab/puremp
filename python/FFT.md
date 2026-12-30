# Fourier transforms and signal processing

`puremp.fft` works with arbitrary-precision real and complex samples.
You can use it with the standard Python installation and a puremp wheel.
Pass an iterable of `Float`, Python float, `Int` or Python integer values
for real data. Single rows and columns of a `FloatMatrix` also work.
Complex transforms additionally accept `Complex` and Python complex
numbers. Inputs retain their stored precision. For decimal data, parse
the original strings with `Float(text, bits)` before transforming them.

Pass `precision` in bits, or omit it to use the maximum input precision.
Native floats and complex numbers contribute 53 bits. Integers use at
least 53 bits and enough bits to retain their exact values. Transforms
use guard bits and nearest rounding. They are approximate, so compare
small residuals with a tolerance appropriate for the signal scale.

## Real and complex spectra

`fft` uses the negative exponential. `ifft` divides by the signal length.
`rfft` returns only nonnegative frequencies. For a nonempty input of
length n there are `n // 2 + 1` bins. Supply the original length to
`irfft` to distinguish even and odd signals. DC and the Nyquist bin of
an even-length signal must be real.

```pycon
>>> from puremp import Float, fft
>>> x = [1, 0, -1, 0]
>>> bins = fft.rfft(x, 128)
>>> bins.precision, len(bins), bins[1] == 2
(128, 3, True)
>>> fft.irfft(bins, len(x)) == tuple(x)
True
>>> tuple(fft.fft(x, 128)) == (0, 2, 0, 2)
True

```

Real results are tuples of `Float`. Complex results are immutable
`ComplexVector` objects. Pass them directly to another transform to
keep the samples in the library. Indexing returns an independent
`Complex` value. Slicing returns a tuple. A vector and the values
retrieved from it stay valid after you release the plan.

## Reusing a plan

For repeated transforms, `FftPlan(length, precision)` precomputes roots
of unity and any required Bluestein kernel. A plan accepts exactly its
original signal length, or the corresponding bin count for `irfft`.

```pycon
>>> plan = fft.FftPlan(7, 160)
>>> values = [Float(i, 160) / 7 for i in range(plan.length)]
>>> recovered = plan.irfft(plan.rfft(values))
>>> max(abs(a - b) for a, b in zip(values, recovered)) < Float(1).ldexp(-145)
True
>>> spectrum = plan.fft([1j] * 7)
>>> abs(spectrum[0] - 7j) < Float(1).ldexp(-145)
True

```

## Periodic signals

Give one period on an evenly spaced grid. Omit the repeated endpoint.
`resample_real` changes the number of points in that period, dropping
frequencies above the new Nyquist limit when downsampling.
`hilbert_transform` and `analytic_signal` also work as plan methods.

```pycon
>>> fft.resample_real([1, -1], 4) == tuple(x)
True
>>> fft.hilbert_transform(x) == (0, 1, 0, -1)
True
>>> tuple(fft.analytic_signal(x)) == (1, 1j, -1, -1j)
True

```

## Linear products

`convolve`, `correlate` and `autocorrelate` return complex vectors.
Their `_real` variants return tuples of real samples. The first two
return the full product, including both edges. Cross-correlation
conjugates its second argument and starts at lag `1 - len(y)`.
Autocorrelation begins at lag zero.

```pycon
>>> fft.convolve_real([1, 2, 3], [4, 5]) == (4, 13, 22, 15)
True
>>> fft.correlate_real([1, 2, 3], [4, 5]) == (5, 14, 23, 12)
True
>>> tuple(fft.autocorrelate([1j, 1])) == (2, -1j)
True

```

## Sine and cosine transforms

Use `dct` and `idct` for cosine coefficients on a midpoint grid.
Use `dst_i` and `idst_i` for sine coefficients on an interior grid or
`dst_ii` and `idst_ii` for a midpoint grid. Each inverse includes
normalization. The [transform guide](../docs/fft.md) gives the exact
scaling conventions.
