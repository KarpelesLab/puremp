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
| Angles | `sinpi`, `cospi` |
| Error functions | `erf`, `erfc`, `erf_inv`, `erfc_inv` |
| Special functions | `gamma`, `ln_gamma`, `digamma`, `zeta`, `airy_ai`, `airy_bi` |
| Probability tails | `gamma_p`, `gamma_q`, `regularized_beta`, `regularized_beta_complement` |

Pass Float operands to preserve a specific precision throughout. Tail
functions use the scalar approximation by default. For certified directed
rounding, use the scalar methods with an explicit rounding mode.
