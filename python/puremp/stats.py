"""Continuous and discrete distributions with arbitrary-precision parameters and results.

Pass rounding=RoundingMode.NEAREST or another rounding mode to request
certified results. Without rounding the methods give numerical estimates.
Use sf and isf directly for small upper-tail probabilities.
"""

from ctypes import POINTER as _pointer, c_size_t as _size, sizeof as _sizeof
from typing import NamedTuple as _NamedTuple

from . import (Float, FloatMatrix, Int, RoundingMode, _fm, _FM, _API, _CInt, _F, _I, _Handle, _integer,
               _U64, _lib, _mode, _precision, _bind)

__all__ = ["Normal", "Uniform", "Exponential", "StudentT", "ChiSquared", "FisherF",
           "Gamma", "Beta", "Weibull", "LogNormal", "Cauchy", "Logistic",
           "Pareto", "Binomial", "Poisson", "NegativeBinomial", "Geometric", "Hypergeometric",
           "Multinomial", "SeedRng", "StreamingStats", "StreamingCovariance",
           "bootstrap_mean_interval", "ConfidenceInterval", "linear_regression", "LinearRegression",
           "quantile", "quantiles", "Empirical", "rank_data", "spearman_correlation",
           "kendall_counts", "KendallCounts", "kendall_tau_b"]

_rng = _API("rng", aggregate=True)
_Rng = _rng.ptr
if hasattr(_lib, "puremp_rng_new"):
    _rng.bind("new", _Rng, _U64)
    _rng.bind("clone", _Rng, _Rng)


class SeedRng(_Handle):
    """Repeatable simulation stream with a 64-bit unsigned seed."""

    __slots__ = ()
    _api = _rng

    def __new__(cls, seed):
        cls._require_api()
        return cls._own(_rng.new(_integer(seed, 64)), ValueError)

    def clone(self):
        """Copy the current position into an independent stream."""
        return type(self)._own(_rng.clone(self))

    __copy__ = clone

    def __deepcopy__(self, memo):
        return self.clone()

    def __reduce__(self):
        raise TypeError("SeedRng cannot be pickled")


def _as_rng(value):
    return value if isinstance(value, SeedRng) else SeedRng(value)


_api = _API("distribution", aggregate=True)
_Dist = _api.ptr
if hasattr(_lib, "puremp_distribution_sample"):
    _api.bind("sample", _F, _Dist, _Rng, _U64)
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

    def sample(self, rng, precision=None):
        """Draw one Float using a SeedRng stream or a fresh integer seed."""
        bits = (max(p.precision for p in self._parameters)
                if precision is None else _precision(precision))
        stream = _as_rng(rng)
        return Float._own(_api.sample(self, stream, bits), ValueError)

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
if hasattr(_lib, "puremp_discrete_sample"):
    _count.bind("sample", _I, _Count, _Rng, _U64)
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

    def sample(self, rng, precision=None):
        """Draw an integer count using a SeedRng stream or a fresh integer seed."""
        bits = self._precision() if precision is None else _precision(precision)
        stream = _as_rng(rng)
        return int(Int._own(_count.sample(self, stream, bits), ValueError))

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
if hasattr(_lib, "puremp_multinomial_sample"):
    _multi.bind("sample", _CInt, _Multi, _Rng, _U64, _pointer(_U64), _size)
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

    def sample(self, rng, precision=None):
        """Draw a tuple of category counts using a SeedRng or integer seed."""
        stream = _as_rng(rng)
        counts = (_U64 * len(self._weights))()
        if not _multi.sample(self, stream, self._precision(precision), counts, len(counts)):
            raise ValueError("puremp Multinomial sampling failed")
        return tuple(counts)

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


_stream = _API("stream", aggregate=True)
_pair_stream = _API("pair_stream", aggregate=True)
_stream_queries = ("mean", "variance", "sample_variance", "std_dev", "sample_std_dev", "min", "max")
_pair_queries = ("covariance", "sample_covariance", "correlation")
if hasattr(_lib, "puremp_stream_new"):
    for _model, _queries, _arity in ((_stream, _stream_queries, 1), (_pair_stream, _pair_queries, 2)):
        _ptr = _model.ptr
        _model.bind("new", _ptr, _U64)
        _model.bind("push", _ptr, _ptr, *(_F,) * _arity)
        _model.bind("merge", _ptr, _ptr, _ptr)
        _model.bind("count", _U64, _ptr)
        for _name in _queries:
            _model.bind(_name, _F, _ptr)
    _pair_stream.bind("x", _stream.ptr, _pair_stream.ptr)
    _pair_stream.bind("y", _stream.ptr, _pair_stream.ptr)


class _Summary(_Handle):
    __slots__ = ("precision",)

    def __new__(cls, precision=53):
        cls._require_api()
        bits = _precision(precision)
        return cls._from_handle(cls._api.new(bits), bits)

    @classmethod
    def _from_handle(cls, ptr, bits):
        result = cls._own(ptr, ValueError)
        object.__setattr__(result, "precision", bits)
        return result

    def __reduce__(self):
        raise TypeError("Streaming summaries cannot be pickled")

    @property
    def count(self):
        """Number of observations in the summary."""
        return self._api.count(self)

    def merge(self, other):
        """Return a summary of both partitions. Precisions must match."""
        if not isinstance(other, type(self)):
            raise TypeError("expected a matching summary")
        return self._from_handle(self._api.merge(self, other), self.precision)


class StreamingStats(_Summary):
    """Immutable single-variable summary. Assign the result of push or merge."""

    __slots__ = ()
    _api = _stream

    def push(self, x):
        """Return a summary including x."""
        return self._from_handle(_stream.push(self, _as_float(x, self.precision)), self.precision)

    def mean(self):
        return Float._own(_stream.mean(self), ValueError)

    def variance(self):
        """Population variance with divisor n."""
        return Float._own(_stream.variance(self), ValueError)

    def sample_variance(self):
        """Sample variance with divisor n-1."""
        return Float._own(_stream.sample_variance(self), ValueError)

    def std_dev(self):
        return Float._own(_stream.std_dev(self), ValueError)

    def sample_std_dev(self):
        return Float._own(_stream.sample_std_dev(self), ValueError)

    def min(self):
        return Float._own(_stream.min(self), ValueError)

    def max(self):
        return Float._own(_stream.max(self), ValueError)


class StreamingCovariance(_Summary):
    """Immutable paired summary with single-variable marginals x and y."""

    __slots__ = ()
    _api = _pair_stream

    def push(self, x, y):
        """Return a summary including the pair (x, y)."""
        result = _pair_stream.push(self, _as_float(x, self.precision), _as_float(y, self.precision))
        return self._from_handle(result, self.precision)

    @property
    def x(self):
        return StreamingStats._from_handle(_pair_stream.x(self), self.precision)

    @property
    def y(self):
        return StreamingStats._from_handle(_pair_stream.y(self), self.precision)

    def covariance(self):
        """Population covariance with divisor n."""
        return Float._own(_pair_stream.covariance(self), ValueError)

    def sample_covariance(self):
        """Sample covariance with divisor n-1."""
        return Float._own(_pair_stream.sample_covariance(self), ValueError)

    def correlation(self):
        """Pearson correlation. Both variables must vary."""
        return Float._own(_pair_stream.correlation(self), ValueError)


_regression = _API("regression", aggregate=True)
_Line = _regression.ptr
if hasattr(_lib, "puremp_regression_fit"):
    _regression.bind("free", None, _Line)
    _regression.bind("fit", _Line, _pointer(_F), _pointer(_F), _size, _U64)
    _regression.bind("predict", _F, _Line, _F, _U64)
    for _name in ("intercept", "slope", "r_squared", "residual_sum_squares"):
        _regression.bind(_name, _F, _Line)


class LinearRegression(_Handle):
    """Least squares line fitted to paired observations."""

    __slots__ = ("precision",)
    _api = _regression

    def __new__(cls, xs, ys, precision=None):
        if not hasattr(_regression, "fit"):
            raise NotImplementedError("Rebuild puremp for linear regression")
        bits = 53 if precision is None else _precision(precision)
        xs = tuple(_as_float(x, bits) for x in xs)
        ys = tuple(_as_float(y, bits) for y in ys)
        if len(xs) != len(ys):
            raise ValueError("paired samples must have the same length")
        if precision is None:
            bits = max((v.precision for column in (xs, ys) for v in column), default=53)
        ptr = _regression.fit(_pointers(xs), _pointers(ys), len(xs), bits)
        fit = cls._own(ptr, ValueError)
        object.__setattr__(fit, "precision", bits)
        return fit

    def __reduce__(self):
        raise TypeError("Regression handles cannot be pickled")

    @property
    def slope(self):
        return Float._own(_regression.slope(self))

    @property
    def intercept(self):
        return Float._own(_regression.intercept(self))

    @property
    def r_squared(self):
        return Float._own(_regression.r_squared(self))

    @property
    def residual_sum_squares(self):
        return Float._own(_regression.residual_sum_squares(self))

    def predict(self, x, precision=None):
        """Evaluate slope * x + intercept with a fused multiply-add."""
        bits = self.precision if precision is None else _precision(precision)
        value = _as_float(x, bits)
        if precision is None:
            bits = max(bits, value.precision)
        return Float._own(_regression.predict(self, value, bits), ValueError)


def linear_regression(xs, ys, precision=None):
    """Fit a least squares line. Requires at least two pairs and varying x."""
    return LinearRegression(xs, ys, precision)


_confidence = _API("confidence", aggregate=True)
_CI = _confidence.ptr
if hasattr(_lib, "puremp_bootstrap_mean_interval"):
    _confidence.bind("free", None, _CI)
    _confidence.bind("lower", _F, _CI)
    _confidence.bind("upper", _F, _CI)
    _bootstrap = _bind("bootstrap_mean_interval", _CI, _pointer(_F), _size, _F,
                       _size, _U64, _Rng, _size)


class ConfidenceInterval(_NamedTuple):
    """Lower and upper endpoints of a confidence interval."""

    lower: Float
    upper: Float


def bootstrap_mean_interval(observations, confidence, resamples, rng, precision=None, *, threads=1):
    """Percentile interval for the mean of independent observations.

    Pass a SeedRng or an unsigned integer seed. Use threads=0 for automatic
    selection. Explicit thread counts above one require the parallel feature.
    """
    if not hasattr(_confidence, "lower"):
        raise NotImplementedError("Rebuild puremp for bootstrap intervals")
    bits = 53 if precision is None else _precision(precision)
    values = tuple(_as_float(x, bits) for x in observations)
    level = _as_float(confidence, bits)
    if precision is None:
        bits = max(level.precision, max((x.precision for x in values), default=0))
    n = _integer(resamples, 8 * _sizeof(_size))
    threads = _integer(threads, 8 * _sizeof(_size))
    ci = _bootstrap(_pointers(values), len(values), level, n, bits, _as_rng(rng), threads)
    if not ci:
        raise ValueError("bootstrap failed, check sample, confidence, resamples and thread support")
    try:
        return ConfidenceInterval(Float._own(_confidence.lower(ci)), Float._own(_confidence.upper(ci)))
    finally:
        _confidence.free(ci)


# FloatMatrix retains the precision of each input and owns the native copy.
# A column and a flat Python iterable describe the same sample.
_empirical = _API("empirical", aggregate=True)
_kendall = _API("kendall", aggregate=True)
_E, _K = _empirical.ptr, _kendall.ptr
if hasattr(_empirical, "free"):
    _empirical.bind("new", _E, _FM)
    _empirical.bind("values", _FM, _E)
    _empirical.bind("five_number_summary", _FM, _E, _U64)
    _empirical.bind("trimmed_mean", _F, _E, _size, _U64)
    for _name in ("median", "interquartile_range", "median_absolute_deviation"):
        _empirical.bind(_name, _F, _E, _U64)
    for _name in ("pmf", "cdf", "sf", "quantile", "isf"):
        _empirical.bind(_name, _F, _E, _F, _U64, _CInt)
    _empirical.bind("quantiles", _FM, _E, _FM, _CInt, _U64, _CInt)
    _fm.bind("quantiles", _FM, _FM, _FM, _CInt, _U64, _CInt)
    _fm.bind("rank_data", _FM, _FM, _CInt, _U64)
    _fm.bind("spearman_correlation", _F, _FM, _FM, _U64)
    _fm.bind("kendall_counts", _K, _FM, _FM)
    for _name in ("concordant", "discordant", "tied_x", "tied_y", "tied_both"):
        _kendall.bind(_name, _I, _K)
    for _name in ("tau_a", "tau_b", "gamma"):
        _kendall.bind(_name, _F, _K, _U64)

_quantile_rules = ("linear", "lower", "higher", "nearest", "midpoint", "inverted_cdf")
_tie_rules = ("average", "minimum", "maximum", "dense", "ordinal")


def _sample(values, precision=None):
    if not hasattr(_empirical, "new"):
        raise NotImplementedError("Rebuild puremp for order statistics")
    bits = 53 if precision is None else _precision(precision)
    if isinstance(values, FloatMatrix):
        return values
    return FloatMatrix((_as_float(x, bits),) for x in values)


def _flatten(matrix):
    return tuple(x for row in matrix for x in row)


def _quantile_matrix(sample, qs, bits, method, rounding):
    queries = _sample(qs, bits)
    rule = _quantile_rules.index(method)
    api = _empirical if isinstance(sample, Empirical) else _fm
    result = api.quantiles(sample, queries, rule, bits, _mode(rounding, RoundingMode))
    return FloatMatrix._own(result, ValueError)


def quantiles(observations, probabilities, precision=None, *, method="linear",
              rounding=RoundingMode.NEAREST):
    """Sample quantiles in query order. Use inverted_cdf for step quantiles."""
    data = _sample(observations, precision)
    return _flatten(_quantile_matrix(data, probabilities, data._bits(precision), method, rounding))


def quantile(observations, q, precision=None, *, method="linear", rounding=RoundingMode.NEAREST):
    """Sample quantile with linear interpolation at q * (n - 1) by default."""
    return quantiles(observations, (q,), precision, method=method, rounding=rounding)[0]


def _rank_matrix(sample, bits, method):
    if not hasattr(_fm, "rank_data"):
        raise NotImplementedError("Rebuild puremp for rank data")
    return FloatMatrix._own(_fm.rank_data(sample, _tie_rules.index(method), bits), ValueError)


def rank_data(observations, precision=None, *, method="average"):
    """One-based ranks with average, minimum, maximum, dense or ordinal ties."""
    data = _sample(observations, precision)
    return _flatten(_rank_matrix(data, data._bits(precision), method))


def spearman_correlation(xs, ys, precision=None):
    """Correlation of average ranks. Both columns must vary."""
    a, b = _sample(xs, precision), _sample(ys, precision)
    bits = max(a._bits(precision), b._bits(precision))
    return Float._own(_fm.spearman_correlation(a, b, bits), ValueError)


class _OrderHandle(_Handle):
    __slots__ = ("precision",)

    def _bits(self, precision):
        return self.precision if precision is None else _precision(precision)

    def __reduce__(self):
        raise TypeError(f"{type(self).__name__} handles cannot be pickled")


class Empirical(_OrderHandle):
    """Immutable empirical distribution. Each observation has equal mass."""

    __slots__ = ()
    _api = _empirical

    def __new__(cls, observations, precision=None):
        sample = _sample(observations, precision)
        result = cls._own(_empirical.new(sample), ValueError)
        object.__setattr__(result, "precision", sample._bits(precision))
        return result

    @property
    def values(self):
        """Sorted tuple of observations at their stored precision."""
        return _flatten(FloatMatrix._own(_empirical.values(self)))

    def _query(self, name, x, precision, rounding):
        bits = self._bits(precision)
        value = _as_float(x, bits)
        return Float._own(getattr(_empirical, name)(self, value, bits,
                                                   _mode(rounding, RoundingMode)), ValueError)

    def pmf(self, x, precision=None, rounding=RoundingMode.NEAREST):
        """Fraction of observations equal to x."""
        return self._query("pmf", x, precision, rounding)

    def cdf(self, x, precision=None, rounding=RoundingMode.NEAREST):
        """Fraction of observations at or below x."""
        return self._query("cdf", x, precision, rounding)

    def sf(self, x, precision=None, rounding=RoundingMode.NEAREST):
        """Fraction of observations strictly above x."""
        return self._query("sf", x, precision, rounding)

    def isf(self, q, precision=None, rounding=RoundingMode.NEAREST):
        """Least observation with an upper tail no greater than q."""
        return self._query("isf", q, precision, rounding)

    def quantile(self, q, precision=None, *, method="inverted_cdf", rounding=RoundingMode.NEAREST):
        """Inverse step CDF by default. Use method='linear' to interpolate."""
        if method == "inverted_cdf":
            return self._query("quantile", q, precision, rounding)
        return self.quantiles((q,), precision, method=method, rounding=rounding)[0]

    def quantiles(self, probabilities, precision=None, *, method="inverted_cdf",
                  rounding=RoundingMode.NEAREST):
        """Quantiles in query order using the stored sample."""
        return _flatten(_quantile_matrix(self, probabilities, self._bits(precision), method, rounding))

    def five_number_summary(self, precision=None):
        """Minimum, lower quartile, median, upper quartile and maximum."""
        result = _empirical.five_number_summary(self, self._bits(precision))
        return _flatten(FloatMatrix._own(result, ValueError))

    def median(self, precision=None):
        """Middle value or the average of both central values."""
        return Float._own(_empirical.median(self, self._bits(precision)), ValueError)

    def interquartile_range(self, precision=None):
        """Third quartile minus the first with one final rounding."""
        return Float._own(_empirical.interquartile_range(self, self._bits(precision)), ValueError)

    def median_absolute_deviation(self, precision=None):
        """Unscaled median distance to the exact median."""
        op = _empirical.median_absolute_deviation
        return Float._own(op(self, self._bits(precision)), ValueError)

    def trimmed_mean(self, count, precision=None):
        """Mean after dropping count observations at each end."""
        n = _integer(count, 8 * _sizeof(_size))
        return Float._own(_empirical.trimmed_mean(self, n, self._bits(precision)), ValueError)


class KendallCounts(_OrderHandle):
    """Immutable classification of all unordered pairs in a paired sample."""

    __slots__ = ()
    _api = _kendall

    def __new__(cls, xs, ys, precision=None):
        a, b = _sample(xs, precision), _sample(ys, precision)
        result = cls._own(_fm.kendall_counts(a, b), ValueError)
        object.__setattr__(result, "precision", max(a._bits(precision), b._bits(precision)))
        return result

    @property
    def concordant(self):
        return int(Int._own(_kendall.concordant(self)))

    @property
    def discordant(self):
        return int(Int._own(_kendall.discordant(self)))

    @property
    def tied_x(self):
        return int(Int._own(_kendall.tied_x(self)))

    @property
    def tied_y(self):
        return int(Int._own(_kendall.tied_y(self)))

    @property
    def tied_both(self):
        return int(Int._own(_kendall.tied_both(self)))

    def tau_a(self, precision=None):
        """Normalize by all pairs."""
        return Float._own(_kendall.tau_a(self, self._bits(precision)), ValueError)

    def tau_b(self, precision=None):
        """Kendall's correlation with corrections for ties."""
        return Float._own(_kendall.tau_b(self, self._bits(precision)), ValueError)

    def gamma(self, precision=None):
        """Goodman–Kruskal gamma excluding all ties."""
        return Float._own(_kendall.gamma(self, self._bits(precision)), ValueError)


def kendall_counts(xs, ys, precision=None):
    """Count concordances, discordances and ties once for multiple statistics."""
    return KendallCounts(xs, ys, precision)


def kendall_tau_b(xs, ys, precision=None):
    """Kendall's tau-b rank correlation in O(n log n) time."""
    return kendall_counts(xs, ys, precision).tau_b()
