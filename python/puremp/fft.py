"""Fourier transforms, periodic resampling and linear signal products.

Transforms are approximate. Real outputs are tuples of Float. Complex
outputs are immutable ComplexVectors which can be reused without copying.
"""

from collections.abc import Sequence
from ctypes import POINTER
from operator import index

from . import (Complex, Float, FloatMatrix, Int, _API, _C, _FM, _Handle, _Size,
               _U64, _bind, _fm, _precision, _size)

__all__ = [
    "ComplexVector", "FftPlan", "fft", "ifft", "rfft", "irfft", "dct", "idct",
    "dst_i", "idst_i", "dst_ii", "idst_ii", "hilbert_transform", "analytic_signal",
    "resample_real", "convolve", "correlate", "autocorrelate", "convolve_real",
    "correlate_real", "autocorrelate_real",
]

_cv = _API("cvector", aggregate=True)
_plan = _API("fft_plan", aggregate=True)
_CV, _Plan = _cv.ptr, _plan.ptr
_cv.bind("new", _CV, POINTER(_C), _Size)
_cv.bind("len", _Size, _CV)
_cv.bind("precision", _U64, _CV)
_cv.bind("get", _C, _CV, _Size)
_plan.bind("new", _Plan, _Size, _U64)
_plan.bind("len", _Size, _Plan)
_plan.bind("precision", _U64, _Plan)
for _name, _src, _dest in [
    ("fft", _CV, _CV), ("ifft", _CV, _CV), ("rfft", _FM, _CV), ("irfft", _CV, _FM),
    ("hilbert_transform", _FM, _FM), ("analytic_signal", _FM, _CV),
]:
    _plan.bind(_name, _dest, _Plan, _src)
_real_transforms = {
    name: _bind(name, _FM, _FM, _U64)
    for name in ("dct", "idct", "dst_i", "idst_i", "dst_ii", "idst_ii", "autocorrelate_real")
}
_resample = _bind("resample_real", _FM, _FM, _Size, _U64)
_convolve = _bind("convolve", _CV, _CV, _CV, _U64)
_correlate = _bind("correlate", _CV, _CV, _CV, _U64)
_auto = _bind("autocorrelate", _CV, _CV, _U64)
_convolve_real = _bind("convolve_real", _FM, _FM, _FM, _U64)
_correlate_real = _bind("correlate_real", _FM, _FM, _FM, _U64)


class ComplexVector(_Handle, Sequence):
    """Immutable samples with zero-based indexing, slicing and iteration."""

    __slots__ = ()
    _api = _cv

    def __new__(cls, values=()):
        if isinstance(values, cls):
            return values
        entries = [Complex._vector_value(x) for x in values]
        pointers = (_C * len(entries))(*(x._as_parameter_ for x in entries))
        return cls._own(_cv.new(pointers, len(entries)), ValueError)

    @property
    def precision(self):
        """Maximum input precision or zero for an empty vector."""
        return _cv.precision(self)

    def __len__(self):
        return _cv.len(self)

    def __getitem__(self, key):
        if isinstance(key, slice):
            return tuple(self[i] for i in range(*key.indices(len(self))))
        i = index(key)
        if i < 0:
            i += len(self)
        if not 0 <= i < len(self):
            raise IndexError("complex vector index out of range")
        return Complex._own(_cv.get(self, i))

    def __iter__(self):
        for i in range(len(self)):
            yield Complex._own(_cv.get(self, i))

    def __reduce__(self):
        return type(self), (tuple(self),)


def _real(values):
    if isinstance(values, FloatMatrix):
        if min(values.shape) > 1:
            raise ValueError("expected a row or column vector")
        return values

    def scalar(x):
        if isinstance(x, (int, Int)):
            return Float(x, max(53, int(x).bit_length()))
        if isinstance(x, (Float, float)):
            return Float(x)
        raise TypeError("expected Float, integer or native float samples")

    return FloatMatrix((scalar(x),) for x in values)


def _samples(ptr):
    column = FloatMatrix._own(ptr, ValueError)
    return tuple(Float._own(_fm.get(column, i, 0)) for i in range(column.rows))


def _bits(precision, *inputs):
    if precision is None:
        return max(x.precision for x in inputs) or 53
    return _precision(precision)


class FftPlan(_Handle):
    """Reusable transforms for one original signal length and output precision."""

    __slots__ = ()
    _api = _plan

    def __new__(cls, length, precision):
        return cls._own(_plan.new(_size(length), _precision(precision)), ValueError)

    @property
    def length(self):
        return _plan.len(self)

    @property
    def precision(self):
        return _plan.precision(self)

    def __reduce__(self):
        return type(self), (self.length, self.precision)

    def fft(self, values):
        """Complex transform with negative sign in the exponent."""
        return ComplexVector._own(_plan.fft(self, ComplexVector(values)), ValueError)

    def ifft(self, bins):
        """Inverse complex transform divided by the signal length."""
        return ComplexVector._own(_plan.ifft(self, ComplexVector(bins)), ValueError)

    def rfft(self, values):
        """Nonnegative frequencies of a real signal."""
        return ComplexVector._own(_plan.rfft(self, _real(values)), ValueError)

    def irfft(self, bins):
        """Reconstruct a real signal from its nonnegative frequencies."""
        return _samples(_plan.irfft(self, ComplexVector(bins)))

    def hilbert_transform(self, values):
        """Periodic Hilbert transform."""
        return _samples(_plan.hilbert_transform(self, _real(values)))

    def analytic_signal(self, values):
        """Real signal with its Hilbert transform as imaginary part."""
        return ComplexVector._own(_plan.analytic_signal(self, _real(values)), ValueError)


def fft(values, precision=None):
    """Return the unscaled complex Fourier transform."""
    x = ComplexVector(values)
    return FftPlan(len(x), _bits(precision, x)).fft(x)


def ifft(bins, precision=None):
    """Inverse complex transform with normalization."""
    x = ComplexVector(bins)
    return FftPlan(len(x), _bits(precision, x)).ifft(x)


def _real_plan(values, precision):
    x = _real(values)
    return FftPlan(x.rows * x.cols, _bits(precision, x)), x


def rfft(values, precision=None):
    """Real-input Fourier transform, DC through floor(n/2)."""
    plan, x = _real_plan(values, precision)
    return plan.rfft(x)


def irfft(bins, length, precision=None):
    """Inverse real transform. Supply the original length to distinguish odd and even grids."""
    x = ComplexVector(bins)
    n = _size(length)
    if len(x) != (n // 2 + 1 if n else 0):
        raise ValueError("bin count does not match the requested signal length")
    return FftPlan(n, _bits(precision, x)).irfft(x)


def hilbert_transform(values, precision=None):
    """Periodic Hilbert transform, with DC and Nyquist set to zero."""
    plan, x = _real_plan(values, precision)
    return plan.hilbert_transform(x)


def analytic_signal(values, precision=None):
    """Real input plus i times its periodic Hilbert transform."""
    plan, x = _real_plan(values, precision)
    return plan.analytic_signal(x)


def resample_real(values, length, precision=None):
    """Resample one period onto another uniform grid with the same origin."""
    x = _real(values)
    return _samples(_resample(x, _size(length), _bits(precision, x)))


def _transform(name, values, precision):
    x = _real(values)
    return _samples(_real_transforms[name](x, _bits(precision, x)))


def dct(values, precision=None):
    """Unscaled type-II cosine transform."""
    return _transform("dct", values, precision)


def idct(values, precision=None):
    """Inverse of dct, including normalization."""
    return _transform("idct", values, precision)


def dst_i(values, precision=None):
    """Type-I sine transform on an interior grid."""
    return _transform("dst_i", values, precision)


def idst_i(values, precision=None):
    """Inverse of dst_i, including normalization."""
    return _transform("idst_i", values, precision)


def dst_ii(values, precision=None):
    """Type-II sine transform on a midpoint grid."""
    return _transform("dst_ii", values, precision)


def idst_ii(values, precision=None):
    """Inverse of dst_ii, including normalization."""
    return _transform("idst_ii", values, precision)


def _product(operation, x, y, precision, *, real=False):
    convert = _real if real else ComplexVector
    a = convert(x)
    b = a if x is y else convert(y)
    result = operation(a, b, _bits(precision, a, b))
    return _samples(result) if real else ComplexVector._own(result, ValueError)


def convolve(x, y, precision=None):
    """Full linear complex convolution."""
    return _product(_convolve, x, y, precision)


def correlate(x, y, precision=None):
    """Complex cross-correlation, conjugating y and starting at lag 1 - len(y)."""
    return _product(_correlate, x, y, precision)


def autocorrelate(x, precision=None):
    """Complex autocorrelation at nonnegative lags."""
    a = ComplexVector(x)
    return ComplexVector._own(_auto(a, _bits(precision, a)), ValueError)


def convolve_real(x, y, precision=None):
    """Full linear real convolution."""
    return _product(_convolve_real, x, y, precision, real=True)


def correlate_real(x, y, precision=None):
    """Real cross-correlation starting at lag 1 - len(y)."""
    return _product(_correlate_real, x, y, precision, real=True)


def autocorrelate_real(x, precision=None):
    """Real autocorrelation at nonnegative lags."""
    return _transform("autocorrelate_real", x, precision)
