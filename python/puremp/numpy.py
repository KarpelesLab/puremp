"""Optional NumPy object arrays and elementwise puremp functions.

Use array() to set input precision. NumPy broadcasts the arrays, and each
element retains the precision and rounding conventions of puremp.Float.
"""
import math
import operator

import numpy as np

from . import Float, RoundingMode, _mode, _precision


def array(values, precision=None, rounding=RoundingMode.NEAREST):
    """Return a new object array of Float values, preserving arbitrary integers.

    With no explicit precision, existing Floats retain their precision and
    other inputs use 53 bits. Use strings for decimals beyond binary64.
    """
    return _convert(values, precision, rounding, False)


def _convert(values, precision, rounding, preserve):
    if precision is not None:
        precision = _precision(precision)
    _mode(rounding, RoundingMode)
    # Request object storage before NumPy infers a common floating dtype for
    # mixed integers and floats. A preexisting numeric array is already typed.
    src = np.asarray(values, dtype=object)
    out = np.empty(src.shape, dtype=object)
    for i, value in enumerate(src.flat):
        if isinstance(value, np.generic):
            if value.dtype.kind == "f" and value.itemsize > 8:
                raise TypeError("use a string for extended-precision numbers")
            value = value.item()
        out.flat[i] = (value if preserve and isinstance(value, Float)
                       else Float(value, precision, rounding))
    return out


def _ufunc(method, arity, outputs=1):
    def apply(x, *args):
        return method(x if isinstance(x, Float) else Float(x), *args)
    apply.__name__ = method.__name__
    return np.frompyfunc(apply, arity, outputs)


# True object ufuncs support broadcasting, out= and where=, without
# converting the results to native floats.
exprel = _ufunc(Float.exprel, 1)
expm1mx = _ufunc(Float.expm1mx, 1)
log1pmx = _ufunc(Float.log1pmx, 1)
coshm1 = _ufunc(Float.coshm1, 1)
sinhc = _ufunc(Float.sinhc, 1)
tanhc = _ufunc(Float.tanhc, 1)
asinhc = _ufunc(Float.asinhc, 1)
sinh_cosh = _ufunc(Float.sinh_cosh, 1, 2)
cosm1 = _ufunc(Float.cosm1, 1)
cospi_m1 = _ufunc(Float.cospi_m1, 1)
sigmoid = _ufunc(Float.sigmoid, 1)
sigmoid_derivative = _ufunc(Float.sigmoid_derivative, 1)
silu = _ufunc(Float.silu, 1)
silu_derivative = _ufunc(Float.silu_derivative, 1)
silu_and_derivative = _ufunc(Float.silu_and_derivative, 1, 2)
gelu = _ufunc(Float.gelu, 1)
gelu_derivative = _ufunc(Float.gelu_derivative, 1)
gelu_and_derivative = _ufunc(Float.gelu_and_derivative, 1, 2)
binary_cross_entropy_with_logits = _ufunc(Float.binary_cross_entropy_with_logits, 2)
binary_cross_entropy_with_logits_and_gradient = _ufunc(Float.binary_cross_entropy_with_logits_and_gradient, 2, 2)
softplus = _ufunc(Float.softplus, 1)
log_sigmoid = _ufunc(Float.log_sigmoid, 1)
logit = _ufunc(Float.logit, 1)
exp2m1 = _ufunc(Float.exp2m1, 1)
exp10m1 = _ufunc(Float.exp10m1, 1)
log2p1 = _ufunc(Float.log2p1, 1)
log10p1 = _ufunc(Float.log10p1, 1)
sinc = _ufunc(Float.sinc, 1)
sincpi = _ufunc(Float.sincpi, 1)
sinpi = _ufunc(Float.sinpi, 1)
cospi = _ufunc(Float.cospi, 1)
erf = _ufunc(Float.erf, 1)
erfc = _ufunc(Float.erfc, 1)
erf_inv = _ufunc(Float.erf_inv, 1)
erfc_inv = _ufunc(Float.erfc_inv, 1)
gamma = _ufunc(Float.gamma, 1)
ln_gamma = _ufunc(Float.ln_gamma, 1)
digamma = _ufunc(Float.digamma, 1)
zeta = _ufunc(Float.riemann_zeta, 1)
airy_ai = _ufunc(Float.airy_ai, 1)
airy_bi = _ufunc(Float.airy_bi, 1)
gamma_p = _ufunc(Float.gamma_p, 2)
gamma_q = _ufunc(Float.gamma_q, 2)
regularized_beta = _ufunc(Float.regularized_beta, 3)
regularized_beta_complement = _ufunc(Float.regularized_beta_complement, 3)
fma = _ufunc(Float.fma, 3)
erfcx = _ufunc(Float.erfcx, 1)
erfi = _ufunc(Float.erfi, 1)
dawson = _ufunc(Float.dawson, 1)
tanpi = _ufunc(Float.tanpi, 1)
asinpi = _ufunc(Float.asinpi, 1)
acospi = _ufunc(Float.acospi, 1)
atanpi = _ufunc(Float.atanpi, 1)
atan2pi = _ufunc(Float.atan2pi, 2)
log1mexp = _ufunc(Float.log1mexp, 1)
logaddexp = _ufunc(Float.logaddexp, 2)
logsubexp = _ufunc(Float.logsubexp, 2)
fmod = _ufunc(Float.fmod, 2)
remainder = _ufunc(Float.remainder, 2)
lambert_w = _ufunc(Float.lambert_w, 1)
lambert_wm1 = _ufunc(Float.lambert_wm1, 1)
si = _ufunc(Float.si, 1)
ci = _ufunc(Float.ci, 1)
cin = _ufunc(Float.cin, 1)
shi = _ufunc(Float.shi, 1)
chi = _ufunc(Float.chi, 1)
si_ci = _ufunc(Float.si_ci, 1, 2)
shi_chi = _ufunc(Float.shi_chi, 1, 2)
fresnel_c = _ufunc(Float.fresnel_c, 1)
fresnel_s = _ufunc(Float.fresnel_s, 1)
hypergeometric_0f1 = _ufunc(Float.hypergeometric_0f1, 2)
hypergeometric_1f1 = _ufunc(Float.hypergeometric_1f1, 3)
hypergeometric_2f1 = _ufunc(Float.hypergeometric_2f1, 4)


def _result(shape, compute):
    if not shape:
        return compute(())
    out = np.empty(shape, dtype=object)
    for index in np.ndindex(shape):
        out[index] = compute(index)
    return out


def _reduce(operation, inputs, axis, keepdims, precision, rounding):
    # Convert once before broadcasting, retaining all bits of Float inputs.
    arrays = np.broadcast_arrays(*(_convert(x, precision, rounding, True) for x in inputs))
    shape = arrays[0].shape
    if axis is None:
        axes = tuple(range(len(shape)))
    elif isinstance(axis, tuple):
        axes = tuple(map(operator.index, axis))
    else:
        axes = (operator.index(axis),)
    # moveaxis checks bounds and rejects duplicate axes. Flatten all reduced
    # dimensions together so cancellation across axes still rounds only once.
    positions = tuple(range(len(shape) - len(axes), len(shape)))
    moved = [np.moveaxis(x, axes, positions) for x in arrays]
    ndim = len(shape) - len(axes)
    remaining = moved[0].shape[:ndim]
    size = math.prod(moved[0].shape[ndim:])
    rows = [x.reshape(remaining + (size,)) for x in moved]

    def compute(index):
        return operation(*(x[index] for x in rows), precision=precision, rounding=rounding)

    out = _result(remaining, compute)
    if keepdims:
        # A signed logarithm is one object, even when it is a tuple.
        if not remaining and isinstance(out, tuple):
            scalar = np.empty((), dtype=object)
            scalar[()] = out
            out = scalar
        reduced = {i % len(shape) for i in axes}
        return np.asarray(out, dtype=object).reshape(
            tuple(1 if i in reduced else n for i, n in enumerate(shape)))
    return out


def sum(x, axis=None, *, keepdims=False, precision=None, rounding=RoundingMode.NEAREST):
    """Exact accumulation with one final rounding per output."""
    return _reduce(Float.sum, (x,), axis, keepdims, precision, rounding)


def norm(x, axis=None, *, keepdims=False, precision=None, rounding=RoundingMode.NEAREST):
    """Euclidean norm over the selected axes with one rounding."""
    return _reduce(Float.norm, (x,), axis, keepdims, precision, rounding)


def mean(x, axis=None, *, keepdims=False, precision=None, rounding=RoundingMode.NEAREST):
    """Arithmetic mean over the selected axes with one final rounding."""
    return _reduce(Float.mean, (x,), axis, keepdims, precision, rounding)


def mean_square(x, axis=None, *, keepdims=False, precision=None, rounding=RoundingMode.NEAREST):
    """Mean square over the selected axes with one final rounding."""
    return _reduce(Float.mean_square, (x,), axis, keepdims, precision, rounding)


def root_mean_square(x, axis=None, *, keepdims=False, precision=None, rounding=RoundingMode.NEAREST):
    """Root mean square over the selected axes with one final rounding."""
    return _reduce(Float.root_mean_square, (x,), axis, keepdims, precision, rounding)


def logsumexp(x, axis=None, *, keepdims=False, precision=None, rounding=RoundingMode.NEAREST):
    """Log of a nonempty sum of exponentials over the selected axes."""
    return _reduce(Float.logsumexp, (x,), axis, keepdims, precision, rounding)


def signed_logsumexp(x, weights, axis=None, *, keepdims=False, precision=None,
                     rounding=RoundingMode.NEAREST):
    """Broadcast weights and return (log magnitude, sign) or None per reduced slice."""
    return _reduce(Float.signed_logsumexp, (x, weights), axis, keepdims, precision, rounding)


def weighted_logsumexp(x, weights, axis=None, *, keepdims=False, precision=None,
                       rounding=RoundingMode.NEAREST):
    """Logarithm of a positive weighted exponential sum per reduced slice."""
    return _reduce(Float.weighted_logsumexp, (x, weights), axis, keepdims, precision, rounding)


def weighted_sum(x, weights, axis=None, *, keepdims=False, precision=None,
                 rounding=RoundingMode.NEAREST):
    """Broadcast the inputs and sum exact products with one rounding."""
    return _reduce(Float.weighted_sum, (x, weights), axis, keepdims, precision, rounding)


def dot(a, b, *, precision=None, rounding=RoundingMode.NEAREST):
    """NumPy dot contraction with one rounding per output component."""
    a, b = (_convert(x, precision, rounding, True) for x in (a, b))
    if not a.ndim or not b.ndim:
        a, b = np.broadcast_arrays(a, b)
        return _result(a.shape, lambda i: a[i].mul(b[i], precision, rounding))
    if b.ndim > 1:
        b = b.swapaxes(-1, -2)
    if a.shape[-1] != b.shape[-1]:
        raise ValueError("mismatched contraction dimensions")
    split = a.ndim - 1
    return _result(a.shape[:-1] + b.shape[:-1],
                   lambda i: Float.dot(a[i[:split]], b[i[split:]], precision, rounding))


def matmul(a, b, *, precision=None, rounding=RoundingMode.NEAREST):
    """Batched matrix product with NumPy broadcasting and one rounding per entry."""
    a, b = (_convert(x, precision, rounding, True) for x in (a, b))
    if not a.ndim or not b.ndim:
        raise ValueError("matmul requires vectors or matrices")
    left, right = a.ndim == 1, b.ndim == 1
    if left:
        a = a[None, :]
    if right:
        b = b[:, None]
    if a.shape[-1] != b.shape[-2]:
        raise ValueError("mismatched contraction dimensions")
    batch = np.broadcast_shapes(a.shape[:-2], b.shape[:-2])
    a = np.broadcast_to(a, batch + a.shape[-2:])
    b = np.broadcast_to(b, batch + b.shape[-2:]).swapaxes(-1, -2)
    out = _result(batch + (a.shape[-2], b.shape[-2]),
                  lambda i: Float.dot(a[i[:-1]], b[i[:-2] + (i[-1],)], precision, rounding))
    if left:
        out = out[..., 0, :]
    if right:
        out = out[..., 0]
    return out.item() if out.ndim == 0 else out
