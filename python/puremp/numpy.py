"""Optional NumPy object arrays and elementwise puremp functions.

Use array() to set input precision. NumPy broadcasts the arrays, and each
element retains the precision and rounding conventions of puremp.Float.
"""
import numpy as np

from . import Float, RoundingMode, _mode, _precision


def array(values, precision=None, rounding=RoundingMode.NEAREST):
    """Return a new object array of Float values, preserving arbitrary integers.

    With no explicit precision, existing Floats retain their precision and
    other inputs use 53 bits. Use strings for decimals beyond binary64.
    """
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
        out.flat[i] = Float(value, precision, rounding)
    return out


def _ufunc(method, arity):
    def apply(x, *args):
        return method(x if isinstance(x, Float) else Float(x), *args)
    apply.__name__ = method.__name__
    return np.frompyfunc(apply, arity, 1)


# True object ufuncs support broadcasting, out= and where=, without
# converting the results to native floats.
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
