"""Continuous and discrete distributions with arbitrary-precision parameters and results.

Pass rounding=RoundingMode.NEAREST or another rounding mode to request
certified results. Without rounding the methods give numerical estimates.
Use sf and isf directly for small upper-tail probabilities.
"""

from . import Float, Int, RoundingMode, _API, _CInt, _F, _I, _Handle, _integer, _U64, _lib, _mode, _precision

__all__ = ["Normal", "Uniform", "Exponential", "StudentT", "ChiSquared", "FisherF",
           "Gamma", "Beta", "Weibull", "LogNormal", "Cauchy", "Logistic",
           "Binomial", "Poisson", "NegativeBinomial"]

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
    for _name in ("gamma", "beta", "weibull", "log_normal", "cauchy", "logistic"):
        if hasattr(_lib, "puremp_distribution_" + _name):
            _api.bind(_name, _Dist, _F, _F)
    for _name in ("logpdf", "logcdf", "logsf", "pdf", "cdf", "sf", "quantile", "isf"):
        if hasattr(_lib, "puremp_distribution_" + _name):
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
        if not hasattr(_api, name):
            raise NotImplementedError(f"Rebuild puremp for {name}")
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

    def logpdf(self, x, precision=None, rounding=None):
        """Log density at x."""
        return self._evaluate("logpdf", x, precision, rounding)

    def logcdf(self, x, precision=None, rounding=None):
        """Log cumulative probability at x."""
        return self._evaluate("logcdf", x, precision, rounding)

    def logsf(self, x, precision=None, rounding=None):
        """Log survival probability at x."""
        return self._evaluate("logsf", x, precision, rounding)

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


class Gamma(_Distribution):
    """Gamma distribution with positive shape and scale."""

    __slots__ = ()

    def __new__(cls, shape, scale=1):
        return cls._create("gamma", shape, scale)


class Beta(_Distribution):
    """Beta distribution on the unit interval with positive shapes."""

    __slots__ = ()

    def __new__(cls, alpha, beta):
        return cls._create("beta", alpha, beta)


class Weibull(_Distribution):
    """Weibull distribution with positive shape and scale."""

    __slots__ = ()

    def __new__(cls, shape, scale=1):
        return cls._create("weibull", shape, scale)


class LogNormal(_Distribution):
    """Lognormal distribution with log mean mu and log standard deviation sigma."""

    __slots__ = ()

    def __new__(cls, mu=0, sigma=1):
        return cls._create("log_normal", mu, sigma)


class Cauchy(_Distribution):
    """Cauchy distribution with finite location and positive scale."""

    __slots__ = ()

    def __new__(cls, location=0, scale=1):
        return cls._create("cauchy", location, scale)


class Logistic(_Distribution):
    """Logistic distribution with finite location and positive scale."""

    __slots__ = ()

    def __new__(cls, location=0, scale=1):
        return cls._create("logistic", location, scale)

_count = _API("discrete", aggregate=True)
_Count = _count.ptr
if hasattr(_lib, "puremp_discrete_free"):
    _count.bind("free", None, _Count)
    _count.bind("binomial", _Count, _F, _U64)
    _count.bind("poisson", _Count, _F)
    _count.bind("negative_binomial", _Count, _F, _F)
    for _name in ("pmf", "logpmf", "cdf", "sf", "logcdf", "logsf"):
        _count.bind(_name, _F, _Count, _U64, _U64, _CInt)
    for _name in ("quantile", "isf"):
        _count.bind(_name, _I, _Count, _F)


class _CountDistribution(_Handle):
    __slots__ = ("_parameters",)
    _api = _count

    @classmethod
    def _create(cls, name, *parameters):
        if not hasattr(_count, name):
            raise NotImplementedError("Rebuild puremp for discrete distributions")
        args = parameters[::-1] if name == "binomial" else parameters
        law = cls._own(getattr(_count, name)(*args), ValueError)
        object.__setattr__(law, "_parameters", parameters)
        return law

    def __reduce__(self):
        return type(self), self._parameters

    def _precision(self):
        return max(x.precision for x in self._parameters if isinstance(x, Float))

    def _evaluate(self, name, k, precision, rounding):
        bits = self._precision() if precision is None else _precision(precision)
        return Float._own(getattr(_count, name)(self, _integer(k, 64), bits,
                                                _mode(rounding, RoundingMode)), ValueError)

    def pmf(self, k, precision=None, rounding=RoundingMode.NEAREST):
        return self._evaluate("pmf", k, precision, rounding)

    def logpmf(self, k, precision=None, rounding=RoundingMode.NEAREST):
        return self._evaluate("logpmf", k, precision, rounding)

    def cdf(self, k, precision=None, rounding=RoundingMode.NEAREST):
        return self._evaluate("cdf", k, precision, rounding)

    def sf(self, k, precision=None, rounding=RoundingMode.NEAREST):
        return self._evaluate("sf", k, precision, rounding)

    def logcdf(self, k, precision=None, rounding=RoundingMode.NEAREST):
        return self._evaluate("logcdf", k, precision, rounding)

    def logsf(self, k, precision=None, rounding=RoundingMode.NEAREST):
        return self._evaluate("logsf", k, precision, rounding)

    def quantile(self, q):
        """Least count k for which P(X ≤ k) ≥ q."""
        return int(Int._own(_count.quantile(self, _as_float(q, self._precision())), ValueError))

    def isf(self, q):
        """Least count k for which P(X > k) ≤ q."""
        return int(Int._own(_count.isf(self, _as_float(q, self._precision())), ValueError))


class Binomial(_CountDistribution):
    """Successes in n independent trials with success probability p."""

    __slots__ = ()

    def __new__(cls, n, p):
        return cls._create("binomial", _integer(n, 64), _as_float(p))


class Poisson(_CountDistribution):
    """Number of events with nonnegative expected count rate."""

    __slots__ = ()

    def __new__(cls, rate):
        return cls._create("poisson", _as_float(rate))


class NegativeBinomial(_CountDistribution):
    """Failures before r successes with success probability p."""

    __slots__ = ()

    def __new__(cls, r, p):
        return cls._create("negative_binomial", _as_float(r), _as_float(p))
