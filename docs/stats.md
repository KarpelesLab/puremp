# Probability, fitting and inference

Enable the `stats` feature and import the types from `puremp::stats`.
Each parameter is a stored binary value. Increasing the result precision
cannot recover digits lost while constructing the input.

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
| `Multinomial::new(n, probabilities)` | Counts across mutually exclusive categories in n independent trials |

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
For univariate discrete laws, `quantile(q)` returns the first support point k with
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

## Sampling and streaming

Every law accepts `sample(bits, &mut rng)` with a caller-supplied
`RandomSource`. Continuous laws return a `Float`. Count laws return
a `u64`, or a `Vec<u64>` for the multinomial. Use `SeedRng` for repeatable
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

For each continuous law, `fit_mle(&xs, bits)` estimates its parameters
from a slice of finite `Float` observations. Use positive observations
for gamma, lognormal, Weibull, Pareto, chi-squared and F, and observations
strictly inside `(0, 1)` for beta. Exponential observations may include
zero if their sum is positive.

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
