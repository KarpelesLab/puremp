# Arbitrary-precision arrays

Install the optional dependency with `pip install 'puremp[numpy]'`.
Use an object array for calculations whose inputs or results need more
precision than binary64. Set the input precision in bits.

```python
>>> import numpy as np
>>> import puremp.numpy as mp
>>> x = mp.array(["0.1", "0.25", "0.5"], 160)
>>> np.sqrt(x)[1].to_string(4)
'0.5000'
>>> np.log(x)[0].precision
160
>>> mp.sinpi(x)[2].to_string(4)
'1.0000'
>>> mp.gamma(mp.array([1, 2, 3], 128)).tolist() == [1, 1, 2]
True

```

Construct arrays from strings or integers to keep all input digits. A
preexisting NumPy numeric array may have rounded its entries already.
Without an explicit precision, `mp.array` preserves existing Float objects
and converts other entries at 53 bits. Use the `rounding` argument to
choose how each input is rounded. Object arrays delegate arithmetic to
the scalar implementation. They trade native NumPy throughput for control
of precision.

Ordinary NumPy functions such as `np.exp`, `np.log`, `np.sin`, `np.arctan2`,
`np.sqrt` and `np.sum` work on these arrays. The following additional
object ufuncs support broadcasting and the `out` and `where` arguments.

| Group | Functions in puremp.numpy |
| --- | --- |
| Fused arithmetic | `fma(x, y, z)` |
| Exponential ratio and remainders | `exprel`, `expm1mx`, `log1pmx` |
| Cosine minus one | `cosm1` (radians), `cospi_m1` (half turns) |
| Hyperbolic functions | `coshm1`, `sinhc`, `tanhc`, `asinhc`, `sinh_cosh` |
| Probability transforms | `sigmoid`, `softplus`, `log_sigmoid`, `logit` |
| Shifted exponentials and logarithms | `exp2m1`, `exp10m1`, `log2p1`, `log10p1` |
| Cardinal sines | `sinc` (radians), `sincpi` (same normalization as `np.sinc`) |
| Angles | `sinpi`, `cospi`, `tanpi`, `asinpi`, `acospi`, `atanpi`, `atan2pi` |
| Error functions | `erf`, `erfc`, `erf_inv`, `erfc_inv`, `erfi`, `erfcx`, `dawson` |
| Special functions | `gamma`, `ln_gamma`, `digamma`, `zeta`, `airy_ai`, `airy_bi` |
| Probability tails | `gamma_p`, `gamma_q`, `regularized_beta`, `regularized_beta_complement` |
| Stable logarithms | `logaddexp`, `logsubexp`, `log1mexp` |
| Remainders | `fmod`, `remainder` |
| Sine and cosine integrals | `si`, `ci`, `cin`, `si_ci`, `shi`, `chi`, `shi_chi` |
| Other special functions | `lambert_w`, `lambert_wm1`, `fresnel_c`, `fresnel_s`, `hypergeometric_0f1`, `hypergeometric_1f1`, `hypergeometric_2f1` |

Pass Float operands to preserve a specific precision throughout. Tail
functions use the scalar approximation by default. For certified directed
rounding, use the scalar methods with an explicit rounding mode.

`s, c = mp.sinh_cosh(x)` fills separate arrays for hyperbolic sine and
cosine in one pass. You can reuse both arrays with `out=(s, c)`.

The same two-output convention applies to `mp.si_ci(x)` and `mp.shi_chi(x)`.
Both require positive inputs. For signed arguments use the individual
`mp.si`, `mp.shi` or `mp.cin` functions.

## Reductions and matrix products

`mp.sum`, `mp.weighted_sum` and `mp.norm` round once per result. Supply
an `axis` or tuple of axes, or omit it to reduce the entire array.
`keepdims=True` leaves length-one axes in the result. Weights broadcast
before reduction. `mp.mean`, `mp.mean_square` and `mp.root_mean_square`
also round once and require nonempty slices. `mp.logsumexp` takes the
same options and requires nonempty slices. `mp.weighted_logsumexp`
and `mp.signed_logsumexp` broadcast weights before summing. The former
requires a positive sum. The latter returns a `(log_magnitude, sign)`
tuple per slice or `None` for an exact zero. A tuple occupies one
element in an object array, including with `keepdims=True`.
`mp.dot` uses NumPy's dot contraction rules and
`mp.matmul` broadcasts matrix batches. Both sum exact products before
rounding each entry.

```python
>>> from puremp import Float
>>> import puremp.numpy as mp
>>> big = Float(2**200, 240)
>>> data = [[big, 1, -big], [3, 4, 0]]
>>> mp.sum(data, axis=1, precision=8).tolist() == [1, 7]
True
>>> mp.matmul(data, [2, 1, 2], precision=8).tolist() == [1, 10]
True
>>> mp.norm(data, axis=-1, keepdims=True).shape
(2, 1)

```

These functions preserve the full precision of existing Float inputs.
For other inputs, `precision` and `rounding` govern initial conversion
and output rounding. The defaults use 53 bits for conversion and the
largest operand precision in each slice for the result. Use `mp.array`
first when you need a different conversion precision. Object arrays
and Python loops over output indices carry overhead for large batches.
