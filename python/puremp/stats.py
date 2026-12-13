"""Continuous and discrete distributions with arbitrary-precision parameters and results.

Pass rounding=RoundingMode.NEAREST or another rounding mode to request
certified results. Without rounding the methods give numerical estimates.
Use sf and isf directly for small upper-tail probabilities.
"""

from ctypes import POINTER as _pointer, c_size_t as _size

from . import Float, Int, RoundingMode, _API, _CInt, _F, _I, _Handle, _integer, _U64, _lib, _mode, _precision

__all__ = ["Normal", "Uniform", "Exponential", "StudentT", "ChiSquared", "FisherF",
           "Gamma", "Beta", "Weibull", "LogNormal", "Cauchy", "Logistic",
           "Pareto", "Binomial", "Poisson", "NegativeBinomial", "Geometric", "Hypergeometric",
           "Multinomial"]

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
    for _name in ("gamma", "beta", "weibull", "log_normal", "cauchy", "logistic", "pareto"):
        if hasattr(_lib, "puremp_distribution_" + _name):
            _api.bind(_name, _Dist, _F, _F)
    if hasattr(_lib, "puremp_distribution_parameter"):
        _api.bind("parameter", _F, _Dist, _size)
        for _name in ("normal", "uniform", "exponential", "student_t", "chi_squared", "fisher_f",
                      "gamma", "beta", "weibull", "log_normal", "cauchy", "logistic", "pareto"):
            _api.bind("fit_" + _name, _Dist, _pointer(_F), _size, _U64)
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


def _pointers(values):
    # Callers retain the Float objects until the native call has returned.
    return (_F * len(values))(*(x._as_parameter_ for x in values))


def _counts(values):
    counts = tuple(_integer(x, 64) for x in values)
    return (_U64 * len(counts))(*counts)


class _Distribution(_Handle):
    __slots__ = ("_parameters",)
    _api = _api

    @classmethod
    def _create(cls, *args):
        name = cls._model
        if not hasattr(_api, name):
            raise NotImplementedError("Rebuild the puremp library for distributions")
        parameters = tuple(_as_float(x) for x in args)
        result = cls._own(getattr(_api, name)(*parameters), ValueError)
        object.__setattr__(result, "_parameters", parameters)
        return result

    @property
    def parameters(self):
        """Tuple of Float parameters in constructor order."""
        return self._parameters

    @classmethod
    def fit_mle(cls, observations, precision=None):
        """Fit independent observations by maximum likelihood.

        Precision defaults to the largest input precision. Numerical fits may
        fail for degenerate samples or when no finite maximum can be found.
        """
        if not hasattr(_api, "parameter"):
            raise NotImplementedError("Rebuild puremp for distribution fitting")
        bits = 53 if precision is None else _precision(precision)
        values = tuple(_as_float(x, bits) for x in observations)
        if precision is None:
            bits = max((x.precision for x in values), default=53)
        fit = getattr(_api, "fit_" + cls._model)
        law = cls._own(fit(_pointers(values), len(values), bits), ValueError)
        arity = 1 if cls._model in ("student_t", "chi_squared", "exponential") else 2
        parameters = tuple(Float._own(_api.parameter(law, i)) for i in range(arity))
        object.__setattr__(law, "_parameters", parameters)
        return law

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
    _model = "normal"

    def __new__(cls, mean=0, std_dev=1):
        return cls._create(mean, std_dev)


class Uniform(_Distribution):
    """Continuous uniform distribution on [lower, upper], lower < upper."""

    __slots__ = ()
    _model = "uniform"

    def __new__(cls, lower=0, upper=1):
        return cls._create(lower, upper)


class Exponential(_Distribution):
    """Exponential distribution with positive rate."""

    __slots__ = ()
    _model = "exponential"

    def __new__(cls, rate=1):
        return cls._create(rate)


class StudentT(_Distribution):
    """Student's t distribution with positive degrees of freedom."""

    __slots__ = ()
    _model = "student_t"

    def __new__(cls, df):
        return cls._create(df)


class ChiSquared(_Distribution):
    """Chi-squared distribution with positive degrees of freedom."""

    __slots__ = ()
    _model = "chi_squared"

    def __new__(cls, df):
        return cls._create(df)


class FisherF(_Distribution):
    """F distribution with positive numerator and denominator degrees of freedom."""

    __slots__ = ()
    _model = "fisher_f"

    def __new__(cls, numerator, denominator):
        return cls._create(numerator, denominator)


class Gamma(_Distribution):
    """Gamma distribution with positive shape and scale."""

    __slots__ = ()
    _model = "gamma"

    def __new__(cls, shape, scale=1):
        return cls._create(shape, scale)


class Beta(_Distribution):
    """Beta distribution on the unit interval with positive shapes."""

    __slots__ = ()
    _model = "beta"

    def __new__(cls, alpha, beta):
        return cls._create(alpha, beta)


class Weibull(_Distribution):
    """Weibull distribution with positive shape and scale."""

    __slots__ = ()
    _model = "weibull"

    def __new__(cls, shape, scale=1):
        return cls._create(shape, scale)


class LogNormal(_Distribution):
    """Lognormal distribution with log mean mu and log standard deviation sigma."""

    __slots__ = ()
    _model = "log_normal"

    def __new__(cls, mu=0, sigma=1):
        return cls._create(mu, sigma)


class Cauchy(_Distribution):
    """Cauchy distribution with finite location and positive scale."""

    __slots__ = ()
    _model = "cauchy"

    def __new__(cls, location=0, scale=1):
        return cls._create(location, scale)


class Logistic(_Distribution):
    """Logistic distribution with finite location and positive scale."""

    __slots__ = ()
    _model = "logistic"

    def __new__(cls, location=0, scale=1):
        return cls._create(location, scale)


class Pareto(_Distribution):
    """Type I Pareto distribution with positive minimum and shape."""

    __slots__ = ()
    _model = "pareto"

    def __new__(cls, minimum, shape):
        return cls._create(minimum, shape)


_count = _API("discrete", aggregate=True)
_Count = _count.ptr
if hasattr(_lib, "puremp_discrete_free"):
    _count.bind("free", None, _Count)
    _count.bind("binomial", _Count, _F, _U64)
    _count.bind("poisson", _Count, _F)
    _count.bind("negative_binomial", _Count, _F, _F)
    if hasattr(_lib, "puremp_discrete_parameter"):
        _count.bind("geometric", _Count, _F)
        _count.bind("hypergeometric", _Count, _U64, _U64, _U64)
        _count.bind("parameter", _F, _Count, _size)
        _count.bind("fit_binomial", _Count, _pointer(_U64), _size, _U64, _U64)
        _count.bind("fit_negative_binomial", _Count, _pointer(_U64), _size, _F, _U64)
        _count.bind("fit_geometric", _Count, _pointer(_U64), _size, _U64)
        _count.bind("fit_poisson", _Count, _pointer(_U64), _size, _U64)
        _count.bind("fit_hypergeometric", _Count, _pointer(_U64), _size, _U64, _U64)
    for _name in ("pmf", "logpmf", "cdf", "sf", "logcdf", "logsf"):
        _count.bind(_name, _F, _Count, _U64, _U64, _CInt)
    for _name in ("quantile", "isf"):
        _count.bind(_name, _I, _Count, _F)


class _CountDistribution(_Handle):
    __slots__ = ("_parameters",)
    _api = _count

    @classmethod
    def _create(cls, *parameters):
        name = cls._model
        if not hasattr(_count, name):
            raise NotImplementedError("Rebuild puremp for discrete distributions")
        args = parameters[::-1] if name == "binomial" else parameters
        law = cls._own(getattr(_count, name)(*args), ValueError)
        object.__setattr__(law, "_parameters", parameters)
        return law

    def __reduce__(self):
        return type(self), self._parameters

    @property
    def parameters(self):
        """Tuple of parameters in Python constructor order."""
        return self._parameters

    @classmethod
    def _fit(cls, observations, *args):
        if not hasattr(_count, "parameter"):
            raise NotImplementedError("Rebuild puremp for distribution fitting")
        counts = _counts(observations)
        fit = getattr(_count, "fit_" + cls._model)
        law = cls._own(fit(counts, len(counts), *args), ValueError)
        index = 1 if cls._model in ("negative_binomial", "hypergeometric") else 0
        fitted = Float._own(_count.parameter(law, index))
        if cls._model == "hypergeometric":
            parameters = (args[0], int(fitted.to_string(0)), args[1])
        else:
            parameters = (*args[:-1], fitted)
        object.__setattr__(law, "_parameters", parameters)
        return law

    def _precision(self):
        return max((x.precision for x in self._parameters if isinstance(x, Float)), default=53)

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
    _model = "binomial"

    def __new__(cls, n, p):
        return cls._create(_integer(n, 64), _as_float(p))

    @classmethod
    def fit_mle(cls, n, observations, precision=53):
        """Estimate success probability at a fixed number n of trials."""
        return cls._fit(observations, _integer(n, 64), _precision(precision))


class Poisson(_CountDistribution):
    """Number of events with nonnegative expected count rate."""

    __slots__ = ()
    _model = "poisson"

    def __new__(cls, rate):
        return cls._create(_as_float(rate))

    @classmethod
    def fit_mle(cls, observations, precision=53):
        """Estimate the event rate from independent counts."""
        return cls._fit(observations, _precision(precision))


class NegativeBinomial(_CountDistribution):
    """Failures before r successes with success probability p."""

    __slots__ = ()
    _model = "negative_binomial"

    def __new__(cls, r, p):
        return cls._create(_as_float(r), _as_float(p))

    @classmethod
    def fit_mle(cls, r, observations, precision=None):
        """Estimate success probability from failure counts at fixed shape r."""
        bits = 53 if precision is None else _precision(precision)
        shape = _as_float(r, bits)
        return cls._fit(observations, shape, shape.precision if precision is None else bits)


class Geometric(_CountDistribution):
    """Number of failures before the first success."""

    __slots__ = ()
    _model = "geometric"

    def __new__(cls, p):
        return cls._create(_as_float(p))

    @classmethod
    def fit_mle(cls, observations, precision=53):
        """Estimate success probability from failure counts."""
        return cls._fit(observations, _precision(precision))


class Hypergeometric(_CountDistribution):
    """Successes among draws without replacement from a finite population."""

    __slots__ = ()
    _model = "hypergeometric"

    def __new__(cls, population, successes, draws):
        return cls._create(_integer(population, 64), _integer(successes, 64), _integer(draws, 64))

    @classmethod
    def fit_mle(cls, population, draws, observations):
        """Estimate successes from independent samples, preferring the larger value in ties."""
        return cls._fit(observations, _integer(population, 64), _integer(draws, 64))


_multi = _API("multinomial", aggregate=True)
_Multi = _multi.ptr
if hasattr(_lib, "puremp_multinomial_new"):
    _multi.bind("new", _Multi, _U64, _pointer(_F), _size)
    _multi.bind("from_weights", _Multi, _U64, _pointer(_F), _size)
    _multi.bind("fit", _Multi, _pointer(_U64), _size)
    _multi.bind("probability", _F, _Multi, _size, _U64)
    for _name in ("pmf", "logpmf"):
        _multi.bind(_name, _F, _Multi, _pointer(_U64), _size, _U64, _CInt)


class Multinomial(_Handle):
    """Category counts in n trials. Probabilities must sum to one exactly."""

    __slots__ = ("_trials", "_weights")
    _api = _multi

    def __new__(cls, n, probabilities):
        return cls._create(n, probabilities, "new")

    @classmethod
    def _create(cls, n, values, name):
        if not hasattr(_multi, "new"):
            raise NotImplementedError("Rebuild puremp for multinomial distributions")
        n = _integer(n, 64)
        weights = tuple(_as_float(x) for x in values)
        law = cls._own(getattr(_multi, name)(n, _pointers(weights), len(weights)), ValueError)
        object.__setattr__(law, "_trials", n)
        object.__setattr__(law, "_weights", weights)
        return law

    @classmethod
    def from_weights(cls, n, weights):
        """Normalize finite nonnegative weights exactly."""
        return cls._create(n, weights, "from_weights")

    @classmethod
    def fit_mle(cls, counts):
        """Estimate exact proportions from a single category-count vector."""
        if not hasattr(_multi, "fit"):
            raise NotImplementedError("Rebuild puremp for multinomial distributions")
        counts = _counts(counts)
        law = cls._own(_multi.fit(counts, len(counts)), ValueError)
        object.__setattr__(law, "_trials", sum(counts))
        object.__setattr__(law, "_weights", tuple(_as_float(x) for x in counts))
        return law

    def __reduce__(self):
        # Preserve exact ratios even when probabilities have infinite binary expansions.
        return type(self).from_weights, (self.trials, self._weights)

    @property
    def trials(self):
        return self._trials

    def _precision(self, precision):
        if precision is not None:
            return _precision(precision)
        return max((x.precision for x in self._weights if isinstance(x, Float)), default=53)

    def probabilities(self, precision=None):
        """Category probabilities individually rounded to nearest."""
        bits = self._precision(precision)
        return tuple(Float._own(_multi.probability(self, i, bits), ValueError)
                     for i in range(len(self._weights)))

    def _evaluate(self, name, counts, precision, rounding):
        counts = _counts(counts)
        bits = self._precision(precision)
        mode = _mode(rounding, RoundingMode)
        return Float._own(getattr(_multi, name)(self, counts, len(counts), bits, mode), ValueError)

    def pmf(self, counts, precision=None, rounding=RoundingMode.NEAREST):
        """Joint probability of the supplied category counts."""
        return self._evaluate("pmf", counts, precision, rounding)

    def logpmf(self, counts, precision=None, rounding=RoundingMode.NEAREST):
        """Natural logarithm of the joint probability."""
        return self._evaluate("logpmf", counts, precision, rounding)
