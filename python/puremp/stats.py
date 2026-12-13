"""Continuous distributions with arbitrary-precision parameters and results.

Pass rounding=RoundingMode.NEAREST or another rounding mode to request
certified results. Without rounding the methods give numerical estimates.
Use sf and isf directly for small upper-tail probabilities.
"""

from . import Float, Int, RoundingMode, _API, _CInt, _F, _Handle, _U64, _lib, _mode, _precision

__all__ = ["Normal", "Uniform", "Exponential", "StudentT", "ChiSquared", "FisherF"]

_api = _API("distribution", aggregate=True)
_Dist = _api.ptr
if hasattr(_lib, "puremp_distribution_free"):
    _api.bind("free", None, _Dist)
    _api.bind("normal", _Dist, _F, _F)
    _api.bind("student_t", _Dist, _F)
    _api.bind("chi_squared", _Dist, _F)
    _api.bind("fisher_f", _Dist, _F, _F)
    if hasattr(_lib, "puremp_distribution_uniform"):
        _api.bind("uniform", _Dist, _F, _F)
        _api.bind("exponential", _Dist, _F)
    for _name in ("pdf", "cdf", "sf", "quantile", "isf"):
        _api.bind(_name, _F, _Dist, _F, _U64)
        if hasattr(_lib, "puremp_distribution_" + _name + "_rounded"):
            _api.bind(_name + "_rounded", _F, _Dist, _F, _U64, _CInt)


def _as_float(value, bits=53):
    if isinstance(value, Float):
        return value
    if isinstance(value, (Int, int)):
        bits = max(bits, int(value).bit_length())
    return Float(value, max(bits, 53))


class _Distribution(_Handle):
    __slots__ = ("_parameters",)
    _api = _api

    @classmethod
    def _create(cls, name, *args):
        if not hasattr(_api, name):
            raise NotImplementedError("Rebuild the puremp library for distributions")
        parameters = tuple(_as_float(x) for x in args)
        result = cls._own(getattr(_api, name)(*parameters), ValueError)
        object.__setattr__(result, "_parameters", parameters)
        return result

    def __reduce__(self):
        return type(self), self._parameters

    def _evaluate(self, name, x, precision, rounding):
        bits = (max(p.precision for p in self._parameters)
                if precision is None else _precision(precision))
        value = _as_float(x, bits)
        if precision is None:
            bits = max(bits, value.precision)
        args = ()
        if rounding is not None:
            name += "_rounded"
            if not hasattr(_api, name):
                raise NotImplementedError("Rebuild puremp for rounded distribution methods")
            args = (_mode(rounding, RoundingMode),)
        return Float._own(getattr(_api, name)(self, value, bits, *args), ValueError)

    def pdf(self, x, precision=None, rounding=None):
        """Probability density at x."""
        return self._evaluate("pdf", x, precision, rounding)

    def cdf(self, x, precision=None, rounding=None):
        """Cumulative probability P(X ≤ x)."""
        return self._evaluate("cdf", x, precision, rounding)

    def sf(self, x, precision=None, rounding=None):
        """Survival probability P(X > x)."""
        return self._evaluate("sf", x, precision, rounding)

    def quantile(self, q, precision=None, rounding=None):
        """Inverse cumulative probability for 0 ≤ q ≤ 1."""
        return self._evaluate("quantile", q, precision, rounding)

    def isf(self, q, precision=None, rounding=None):
        """Inverse survival probability for 0 ≤ q ≤ 1."""
        return self._evaluate("isf", q, precision, rounding)


class Normal(_Distribution):
    """Normal distribution with finite mean and positive standard deviation."""

    __slots__ = ()

    def __new__(cls, mean=0, std_dev=1):
        return cls._create("normal", mean, std_dev)


class Uniform(_Distribution):
    """Continuous uniform distribution on [lower, upper], lower < upper."""

    __slots__ = ()

    def __new__(cls, lower=0, upper=1):
        return cls._create("uniform", lower, upper)


class Exponential(_Distribution):
    """Exponential distribution with positive rate."""

    __slots__ = ()

    def __new__(cls, rate=1):
        return cls._create("exponential", rate)


class StudentT(_Distribution):
    """Student's t distribution with positive degrees of freedom."""

    __slots__ = ()

    def __new__(cls, df):
        return cls._create("student_t", df)


class ChiSquared(_Distribution):
    """Chi-squared distribution with positive degrees of freedom."""

    __slots__ = ()

    def __new__(cls, df):
        return cls._create("chi_squared", df)


class FisherF(_Distribution):
    """F distribution with positive numerator and denominator degrees of freedom."""

    __slots__ = ()

    def __new__(cls, numerator, denominator):
        return cls._create("fisher_f", numerator, denominator)
