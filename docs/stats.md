# Probability, fitting and inference

Enable the `stats` feature and import the types from `puremp::stats`.
Each parameter is a stored binary value. Increasing the result precision
cannot recover digits lost while constructing the input.

## Batch statistics

Use `mean`, `variance`, `std_dev`, `covariance`, `correlation` and
`linear_regression` for slices of observations. For sample estimates
with divisor n−1, use `sample_variance`, `sample_std_dev` or
`sample_covariance`. Use `mean_square` for average power and
`root_mean_square` for the RMS amplitude, including any DC offset.
All these functions have [parallel](parallel.md) versions with the
suffix `_parallel` and the same arguments.

The arithmetic mean, mean square and RMS each round once, even for
widely separated exponents. For a specific rounding direction use
`Float::checked_mean`, `Float::checked_mean_square` or
`Float::checked_root_mean_square`. All three require a nonempty
finite sample. RMS takes the square root before rounding.

For centered moments of each column, the implementation counts the bits between the lowest
and highest input bit positions and adds the bit length
of the observation count. For significands wider than 128 bits, it
excludes trailing zero bits from the span. If each column needs at
most 4096 bits, the sums, products and centered differences are exact
before division or square root. In this range, standard deviations
and Pearson correlations round once from the exact ratio, so a small
observation can still decide a rounding tie. This preserves small
variations around a large offset. The two columns can have very different
scales. If a
column exceeds this limit, second moments and regression use the serial
centered calculation to bound temporary storage.

## Quantiles

`quantile(&xs, &q, bits)` interpolates at the zero-based position
`q × (n−1)` in linear time. For q = 0 or 1 it scans directly for the
minimum or maximum. The position uses the stored binary value of q.
The final result rounds once, even if the endpoints have very different
magnitudes.

Use `quantiles` to ask for several percentiles at once. It validates
the sample once and partitions a temporary array of references around
the required ranks. It keeps the input intact, accepts repeated queries
and returns the results in query order.

```rust
use puremp::{Float, RoundingMode::Nearest, stats::{quantiles, quantiles_with, QuantileMethod}};

let f = |x| Float::from_f64(x, 96, Nearest);
let sample = [12., 2., 5., 9.].map(f);
let qs = [0.5, 0.25, 0.75].map(f);
assert_eq!(quantiles(&sample, &qs, 96)?, [7., 4.25, 9.75].map(f));
let observed = quantiles_with(&sample, &qs, QuantileMethod::InvertedCdf, 96)?;
assert_eq!(observed, [5., 2., 9.].map(f));
# Ok::<(), puremp::Error>(())
```

Choose a `QuantileMethod` with `quantile_with` or `quantiles_with`.

| Method | Rule |
|---|---|
| `Linear` (default) | Linear interpolation at q(n−1), Hyndman–Fan type 7 |
| `Lower`, `Higher` | Round the position down or up |
| `Nearest` | Nearest position, with ties going to the even index |
| `Midpoint` | Average of the bracketing observations for a fractional position |
| `InvertedCdf` | First observation where the cumulative fraction reaches q, Hyndman–Fan type 1 |

The checked variants `checked_quantile` and `checked_quantiles` take
the same arguments as the `_with` functions and a final rounding mode.
It controls the value, independently of the rank rule. In sorted order
−0 precedes +0. Both count toward the same cumulative probability.

## Repeated queries and robust summaries

Use `Empirical::new(&xs)` to sort a copy or `Empirical::from_vec(xs)`
to sort an owned sample in place. Each observation has mass 1/n.
Repeated values contribute once per occurrence, including both signs
of zero. `equal_range` gives the range of matching indices in
`as_slice()`. Its endpoints count values strictly below and at or
below the query.

`pmf`, `cdf` and `sf` use binary search. The survival function counts
values strictly above the query directly, so a tiny tail survives even
if the CDF rounds to one. The `checked_` versions take a rounding mode.

**The two quantile defaults differ.** The distribution's `quantile` and
`quantiles` invert its step CDF, selecting observed values. The free sample
functions use linear interpolation. Use `quantile_with` or `quantiles_with`
to specify a rule in either interface. The distribution's `isf` takes
an upper-tail probability directly.

```rust
use puremp::{Float, RoundingMode::Nearest, stats::Empirical};

let f = |x| Float::from_f64(x, 96, Nearest);
let data = Empirical::new(&[3., 100., 5., 3., 1., 6.].map(f))?;
assert_eq!(data.equal_range(&f(3.))?, 1..3);
assert_eq!(data.cdf(&f(3.), 96)?, f(0.5));
assert_eq!(data.quantile(&f(0.5), 96)?, f(3.));
assert_eq!(data.median(96)?, f(4.));
assert_eq!(data.trimmed_mean(1, 96)?, f(4.25));
assert_eq!(data.median_absolute_deviation(96)?, f(1.5));
# Ok::<(), puremp::Error>(())
```

`five_number_summary` returns the minimum, linearly interpolated
quartiles, median and maximum in ascending order. For the spread, use
`interquartile_range` to subtract the quartiles **before** rounding.
`median_absolute_deviation` computes the unscaled median of the absolute
distances to the exact sample median. It searches the ordered distances
on either side of the center in O(log n) steps without sorting a second
sample. `trimmed_mean(count, bits)` excludes that many observations at
each end and requires at least one remaining observation.

## Ranks and association

`rank_data` returns one-based ranks in the original input order.
`TieMethod::Average` assigns the mean of the occupied ranks.
`Minimum` and `Maximum` use either end of the tied block, `Dense`
numbers distinct values without gaps, and `Ordinal` breaks ties by
input position. Both signs of zero form one tie.

Use `spearman_correlation` for Pearson correlation of average ranks.
The calculation uses doubled integer ranks, so a low requested precision
cannot merge adjacent ranks before computing the correlation.

`kendall_counts` classifies pairs in O(n log n) time and O(n) space.
Each pair counts once as concordant, discordant, tied only in x, tied
only in y or tied in both. Reuse those exact counts to calculate several
measures. Each has numerator concordant minus discordant.

| Method | Denominator |
|---|---|
| `tau_a` | All pairs |
| `tau_b` | Geometric mean of the numbers of pairs untied in each variable |
| `gamma` | Concordant plus discordant pairs |

For `tau_b` alone, use `kendall_tau_b`. The coefficients round once to
nearest even. Association requires at least two paired observations.
A zero denominator gives `Error::Domain`, including constant columns
for Spearman correlation and Kendall's tau-b.

```rust
use puremp::{Float, RoundingMode::Nearest, stats::{kendall_counts, spearman_correlation}};

let f = |x| Float::from_f64(x, 80, Nearest);
let x = [1., 2., 3., 4.].map(f);
let y = [1., 1., 3., 2.].map(f);
let pairs = kendall_counts(&x, &y)?;
assert_eq!((pairs.concordant(), pairs.discordant(), pairs.tied_y()), (4, 1, 1));
assert_eq!(pairs.tau_a(80)?, f(0.5));
assert!(spearman_correlation(&x, &y, 80)? > f(0.5));
# Ok::<(), puremp::Error>(())
```

## Selecting a distribution

| Constructor | Interpretation |
|---|---|
| `Normal::new(mean, std_dev)` | Positive standard deviation |
| `LogNormal::new(mu, sigma)` | Mean and standard deviation of the **natural log** |
| `Uniform::new(lower, upper)` | Continuous interval with lower < upper |
| `Exponential::new(rate)` | Mean 1/rate |
| `Gamma::new(shape, scale)` | Mean shape × scale |
| `Weibull::new(shape, scale)` | Survival probability exp(−(x/scale)^shape) for x ≥ 0 |
| `Pareto::new(minimum, shape)` | Type I with survival probability (minimum/x)^shape for x ≥ minimum > 0 |
| `Beta::new(alpha, beta)` | Positive shapes on `[0, 1]` |
| `Cauchy::new(location, scale)` | Median location and positive scale |
| `Logistic::new(location, scale)` | Mean location and positive scale |
| `StudentT::new(df)`, `ChiSquared::new(df)`, `FisherF::new(df1, df2)` | Positive degrees of freedom |
| `Binomial::new(n, p)` | Success count in n trials with 0 ≤ p ≤ 1 |
| `Poisson::new(rate)` | Event count with expected value rate ≥ 0 |
| `NegativeBinomial::new(r, p)` | Failures before r successes, generalized to real r > 0 and 0 < p ≤ 1 |
| `Geometric::new(p)` | Failures **before** the first success with 0 < p ≤ 1 |
| `Hypergeometric::new(population, successes, draws)` | Marked items among draws without replacement |
| `Categorical::new(probabilities)` | Zero-based index of one category |
| `Multinomial::new(n, probabilities)` | Counts across mutually exclusive categories in n independent trials |
| `Dirichlet::new(alpha)` | Random probabilities for at least two categories, with positive concentrations |
| `MultivariateNormal::new(mean, covariance)` | Joint normal distribution with positive definite covariance, requires `linalg` |

## Small probabilities and logarithms

Use `sf` for P(X > x) and `isf` for its inverse. Passing the desired upper
tail directly preserves probabilities that would disappear when subtracting
from one. Use `logcdf`, `logsf` and `logpdf` (or `logpmf`) for natural logs.
Zero mass or density gives negative infinity. These operations can
still succeed when the intermediate probability would exceed the exponent
range. For example, the normal law uses the scaled complementary error
function to evaluate its far log tail.

```rust
use puremp::{Float, Int, RoundingMode::Nearest, stats::Normal};
fn main() -> puremp::Result<()> {
    let z = Normal::standard(96)?;
    let x = Float::from_int_exp(&Int::ONE, 100, 96, Nearest);
    let log_tail = z.checked_logsf(&x, 96, Nearest)?;
    assert!(log_tail.is_finite() && log_tail.is_sign_negative());
    Ok(())
}
```

The `checked_` methods accept a rounding mode. They return a certified
result on success. Working precision and special-function budgets still
apply. The shorter methods on some continuous laws use approximations.
For scalar count laws, `quantile(q)` returns the first support point k with
CDF(k) ≥ q. Similarly `isf(q)` finds the first point with SF(k) ≤ q.
These searches compare directed values against q at its own precision.
An infinite endpoint or a required count beyond `u64` gives `Error::Overflow`.

## Category counts

`Multinomial::new` requires probabilities whose stored binary values sum
to one exactly. Use `from_weights` to normalize nonnegative weights such
as 1 and 2 without rounding a third. `probability(index, bits)` uses a
zero-based category index. `probabilities(bits)` rounds each proportion
separately, so the returned values may sum to slightly more or less
than one. `pmf` and `logpmf` use the original ratios.

```rust
use puremp::{Float, RoundingMode::Nearest, stats::Multinomial};
fn main() -> puremp::Result<()> {
    let f = |x| Float::from_f64(x, 96, Nearest);
    let model = Multinomial::from_weights(3, &[f(1.), f(2.)])?;
    assert_eq!(model.pmf(&[1, 2], 96)?, f(4.) / f(9.));
    assert_eq!(model.pmf(&[1, 1], 96)?, f(0.));
    Ok(())
}
```

A count vector with the wrong length gives `Error::Domain`. A vector
with the wrong total has zero probability. Exact evaluation limits
nontrivial cases to 65,536 trials and 2²² estimated denominator bits.
The hypergeometric law evaluates exact sums over a support of up to
4,097 points.

Use `Categorical::from_weights(&weights)` for a single category draw or
`Categorical::fit_mle(&counts)` to fit relative frequencies. The sampler
searches cumulative integer weights, so zero-weight categories are skipped
and rare categories retain their exact relative weights. Supply a valid
zero-based index to `pmf` and `logpmf`.

## Bayesian updates

Each method returns a new posterior at the requested precision. Use the
same parameter order as for the prior.

| Prior and update | Observations |
|---|---|
| `Beta::posterior_binomial(successes, trials, bits)` | Successes among independent trials |
| `Gamma::posterior_poisson(events, &exposure, bits)` | Events over a known positive exposure. Gamma uses shape and **scale** |
| `Normal::posterior_mean(&xs, &std_dev, bits)` | Normal observations with common known standard deviation and unknown mean |
| `Dirichlet::posterior_multinomial(&counts, bits)` | Aggregate counts in category order |

```rust
use puremp::{Float, RoundingMode::Nearest, stats::Dirichlet};
fn main() -> puremp::Result<()> {
    let f = |x| Float::from_f64(x, 96, Nearest);
    let prior = Dirichlet::new(vec![f(1.), f(1.), f(1.)])?;
    let posterior = prior.posterior_multinomial(&[3, 1, 1], 96)?;
    let next = posterior.predictive()?;
    assert_eq!(next.pmf(0, 96)?, f(0.5));
    Ok(())
}
```

`Dirichlet::predictive` gives a categorical law for the next observation.
The Dirichlet density uses the first k−1 coordinates of a probability vector.
Pass all k positive coordinates to `pdf` and `logpdf`. They must sum to one
exactly. `sample` normalizes independent gamma draws. The final rounding
of each component can change the total, so use `logpdf_from_weights` to
renormalize positive rounded vectors.

## Joint normal data

Enable `linalg` alongside `stats`. Supply a mean vector and a symmetric
positive definite covariance matrix. `MultivariateNormal` uses a Cholesky
factor for `pdf`, `logpdf` and correlated sampling. To estimate both parameters
use `MultivariateNormal::fit_mle(&matrix, bits)` with one independent
observation per row. The covariance uses divisor n. There must be more rows
than columns and the centered columns must have full numerical rank.

## Sampling and streaming

Every law accepts `sample(bits, &mut rng)` with a caller-supplied
`RandomSource`. Continuous laws return a `Float` for scalar observations
and a `Vec<Float>` for vectors. Count laws return a `u64`, or a `Vec<u64>`
for the multinomial. A categorical draw gives a `usize` index.
Use `SeedRng` for repeatable
experiments. `Float::random_unit` gives a uniform point on a binary grid
in `[0, 1)`. Distribution samplers that invert a continuous or discrete
CDF use interior grid points at working precision. Their attainable tails
depend on that precision. Final rounding can reach a finite endpoint.

Gamma sampling uses Marsaglia–Tsang proposals with at most 128 attempts.
Beta, chi-squared, Student and F use independent gamma or normal draws.
Hypergeometric and multinomial sampling use bounded integer draws with
at most 128 attempts per draw. The multinomial sampler permits at most
2²⁰ trials. Exhausted rejection budgets give `Error::NoConvergence`.

```rust
use puremp::{SeedRng, stats::{Normal, StreamingStats}};
fn main() -> puremp::Result<()> {
    let mut rng = SeedRng::new(42);
    let model = Normal::standard(80)?;
    let mut summary = StreamingStats::new(80)?;
    for _ in 0..16 {
        summary.push(&model.sample(80, &mut rng)?)?;
    }
    assert_eq!(summary.count(), 16);
    assert!(summary.sample_std_dev()?.is_finite());
    Ok(())
}
```

Use `StreamingStats` for a single column and `StreamingCovariance` for
paired observations. Both support `merge` for disjoint partitions of
the same output precision. Storage is independent of stream length.
Merge order can affect the last bits. The sample variance and covariance
use divisor n−1 and require two observations. Their population versions
use n and require one. Correlation requires both variables to vary.

## Fitting independent observations

For each continuous univariate law, `fit_mle(&xs, bits)` estimates its parameters
from a slice of finite `Float` observations. Use positive observations
for gamma, lognormal, Weibull, Pareto, chi-squared and F, and observations
strictly inside `(0, 1)` for beta. Exponential observations may include
zero if their sum is positive.

With `parallel` enabled, `Normal`, `LogNormal`, `Gamma` and `Exponential`
also accept `fit_mle_parallel(&xs, bits)`. Normal and lognormal fits use
the [batch moment accumulator](#batch-statistics) when the data fit its
bit limit. The logarithms for lognormal and gamma fits can run concurrently.
The gamma shape iteration still runs in order. Both entry points use the
same validation and rounding.

* Normal and lognormal use the population divisor n. Uniform rounds its
  endpoints outward. Pareto rounds its fitted minimum downward.
* Gamma and Weibull solve profile equations for shape before calculating
  scale. Chi-squared and Student estimate degrees of freedom. Student's
  location is fixed at zero and scale at one.
* Beta, F, Cauchy and logistic solve two likelihood equations by damped
  Newton iteration. These estimates require positive observed information
  at the numerical root. For a Cauchy sample with exactly two equally
  frequent values, the fit selects midpoint and half-range.

Invalid or degenerate data can give `Error::Domain`. Iterative fits can
return `Error::NoConvergence` when there is no finite interior solution
or the iteration fails. Check the suitability of the fitted model
separately from numerical convergence.

For counts use `Poisson::fit_mle(&counts, bits)`,
`Geometric::fit_mle(&counts, bits)`, `Binomial::fit_mle(trials, &counts, bits)`
or `NegativeBinomial::fit_mle(shape, &counts, bits)` with a slice of `u64`.
The last method holds shape fixed and estimates the success probability.
`Hypergeometric::fit_mle(population, draws, &counts)` estimates the number
of marked items from independent samples, choosing the larger maximizer
in a tie. Replace each sample before drawing the next one.
`Multinomial::fit_mle(&counts)` takes a single vector of category counts
and stores their exact proportions.

```rust
use puremp::{Float, RoundingMode::Nearest, stats::{Binomial, binomial_proportion_interval}};
fn main() -> puremp::Result<()> {
    let fit = Binomial::fit_mle(4, &[1, 2, 3], 96)?;
    let confidence = Float::from_f64(0.95, 96, Nearest);
    let limits = binomial_proportion_interval(6, 12, &confidence, 96)?;
    assert!(limits.lower < *fit.probability() && limits.upper > *fit.probability());
    Ok(())
}
```

## Central confidence intervals

Pass a confidence level strictly between zero and one. The endpoints
are stored in `ConfidenceInterval::lower` and `ConfidenceInterval::upper`.

* `normal_mean_interval(&xs, &confidence, bits)` uses the Student t pivot
  for an independent normal sample with unknown variance and at least
  two observations. The endpoints are numerical estimates.
* `binomial_proportion_interval(successes, trials, &confidence, bits)`
  inverts binomial tails by the Clopper–Pearson method.
* `poisson_rate_interval(count, &exposure, &confidence, bits)` uses
  Garwood limits divided by a known positive exposure.
* `exponential_rate_interval(&xs, &confidence, bits)` uses the gamma
  distribution of rate times total waiting time.

The last three methods enclose the model-based limits by rounding
outward. Sampling coverage depends on the assumptions of the model.
Discrete confidence intervals can exceed the requested coverage.

## Hypothesis tests and linear regression

`one_sample_t_test` compares the mean of independent normal observations
to a specified value. `welch_t_test` compares two independent means with
potentially different variances. The difference is first mean minus
second mean. Choose `Alternative::Less`, `Greater` or `TwoSided`.
Each `TestResult` contains the statistic, reference degrees of freedom
and p-value.

`chi_square_test` compares observed counts against positive, fixed
expected counts with the same total. Its upper tail uses k−1 degrees
of freedom for k categories. Small expected counts can make this
approximation unreliable. The test makes no degrees-of-freedom adjustment
for parameters estimated from the observations.

```rust
use puremp::{Float, RoundingMode::Nearest, stats::{
    Alternative, linear_regression, one_sample_t_test,
}};
fn main() -> puremp::Result<()> {
    let f = |x| Float::from_f64(x, 96, Nearest);
    let x = [1., 2., 3.].map(f);
    let y = [3., 5., 7.].map(f);
    let test = one_sample_t_test(&x, &f(2.), Alternative::TwoSided, 96)?;
    assert_eq!(test.p_value, f(1.));
    let line = linear_regression(&x, &y, 96)?;
    assert_eq!(line.predict(&f(4.), 96)?, f(9.));
    assert_eq!(line.r_squared, f(1.));
    Ok(())
}
```

The least-squares fit includes an intercept. It requires equal column
lengths, at least two pairs and a nonconstant predictor. A constant
response has `r_squared` equal to one by convention.

### Multiple predictors

With `stats,linalg` enabled, pass a `Matrix<Float>` with one observation per
row and a response slice of equal length. Both models add an intercept.
Omit the column of ones. Supply at least one predictor, more rows than
predictors and linearly independent centered columns.

* `multiple_linear_regression(&matrix, &y, bits)` uses Householder QR.
  The result includes `intercept`, `coefficients`, `r_squared` and
  `residual_sum_squares`. Call `predict(&row, bits)` for a fitted response.
* `logistic_regression(&matrix, &y, bits, max_iterations)` fits binary
  responses using damped Newton steps. Include both classes as exact
  zeros and ones. `predict(&row, bits)` gives the probability of class one.
  The fit reports `log_likelihood` and `iterations`. Separation may prevent a
  finite optimum. Unresolved curvature or failure to converge within the
  iteration limit gives `Error::NoConvergence`.

For a fitted logistic model, `predict_log_odds(&row, bits)` adds the
intercept and all predictor products before rounding once. For probabilities,
the model keeps guard bits in this linear predictor before applying the
logistic function. The following calls preserve small tails even when the
opposite class probability rounds to one.

| Method | Result |
| --- | --- |
| `predict_probabilities(&row, bits)` | Pair of class probabilities in order (zero, one). |
| `predict_log_probabilities(&row, bits)` | Natural logarithms of both probabilities in the same order. |
| `predict_log_probability(&row, success, bits)` | One log probability. Pass `true` for class one and `false` for class zero. |

The pair methods return an error if either result exceeds the available
exponent range. A single log probability can remain representable even
when the probability itself is too small. For example, with log odds −1000,
the class-one log probability is about −1000, while the class-zero log
probability is close to −exp(−1000).

When many rows repeat, the logistic solver evaluates each distinct
predictor and response combination once per Newton trial. It restores
the rounded contributions in observation order before taking sums.
This preserves the weight of every observation.

Enable `parallel` alongside `stats,linalg` to call
`multiple_linear_regression_parallel` and `logistic_regression_parallel`
with the same arguments. Workers share the QR work and evaluate residuals
or likelihood contributions independently. Results are combined in
observation order.

### Continuous goodness of fit

`kolmogorov_smirnov_test` measures the largest absolute CDF discrepancy.
`anderson_darling_test` puts more weight on discrepancies in the tails.
Both take independent observations and a fixed continuous null CDF.
Parameters must be specified independently of the tested data. The CDF
callback takes an observation and a working precision, and must return a
nondecreasing probability in `[0, 1]`. For Anderson–Darling a CDF rounded
to either endpoint gives an infinite statistic.

```rust
use puremp::{Float, RoundingMode::Nearest, SeedRng, stats::{Normal, kolmogorov_smirnov_test}};
fn main() -> puremp::Result<()> {
    let normal = Normal::standard(96)?;
    let xs = [-1., 0., 1.].map(|x| Float::from_f64(x, 96, Nearest));
    let result = kolmogorov_smirnov_test(
        &xs, |x, p| normal.cdf(x, p), 99, 96, &mut SeedRng::new(7),
    )?;
    assert_eq!(result.simulations, 99);
    assert!(result.p_value > Float::zero(96));
    Ok(())
}
```

Both tests estimate the null tail using uniform simulations of the same
sample size. `GoodnessOfFit` reports the observed statistic and the number
of simulated statistics at least as large. The Monte Carlo p-value is
`(exceedances + 1) / (simulations + 1)`. Increase the number of simulations
to resolve smaller probabilities.

With `stats,parallel` enabled, `kolmogorov_smirnov_test_parallel` and
`anderson_darling_test_parallel` distribute the simulation work over
threads. The caller evaluates the CDF and draws random bytes in serial
order, buffering up to 8 MiB. A successful call gives the same test result
and final random stream position at every thread count.

Anderson–Darling uses bounded logarithm estimates to decide whether a
simulated statistic is at least as large as the observed value. For close comparisons
and extreme probabilities it evaluates the full statistic at working
precision. The observed statistic always uses the full calculation.

## Percentile bootstrap

`bootstrap_mean_interval` resamples independent observations with
replacement. Pass a statistic such as `median` to `bootstrap_interval`
for other estimates. Each replicate has the original sample size.
The endpoints are interpolated quantiles of the replicate estimates.
The callback receives the resample and a working precision. It must
return a finite result even on constant resamples, or the error
propagates to the caller.

```rust
use puremp::{Float, RoundingMode::Nearest, SeedRng, stats::{bootstrap_interval, median}};
fn main() -> puremp::Result<()> {
    let f = |x| Float::from_f64(x, 80, Nearest);
    let data = [1., 2., 3., 4., 9.].map(f);
    let mut rng = SeedRng::new(13);
    let ci = bootstrap_interval(&data, &f(0.95), 500, 80, &mut rng, median)?;
    assert!(ci.lower <= ci.upper);
    Ok(())
}
```

At least two replicates are required. Use enough replicates to resolve
both tails and check sensitivity to the random seed. Increasing arithmetic
precision alone cannot reduce Monte Carlo variation.

With `stats,parallel` enabled, `bootstrap_mean_interval_parallel` and
`bootstrap_interval_parallel` accept the same arguments. Use
`puremp::parallel::with_threads(4, || ...)` to set a worker limit. The
caller draws indices in order and workers evaluate replicates. A deterministic
`Fn + Sync` statistic gives the same successful result and final random stream
position as the serial call. On error the stream may have advanced through
the current batch. Budget space for one sample per worker, up to 2²⁰ buffered
indices in total, and one estimate per replicate.
