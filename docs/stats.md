# Probability, fitting and confidence limits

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
| `Beta::new(alpha, beta)` | Positive shapes on `[0, 1]` |
| `Cauchy::new(location, scale)` | Median location and positive scale |
| `Logistic::new(location, scale)` | Mean location and positive scale |
| `StudentT::new(df)`, `ChiSquared::new(df)`, `FisherF::new(df1, df2)` | Positive degrees of freedom |
| `Binomial::new(n, p)` | Success count in n trials with 0 ≤ p ≤ 1 |
| `Poisson::new(rate)` | Event count with expected value rate ≥ 0 |
| `NegativeBinomial::new(r, p)` | Failures before r successes, generalized to real r > 0 and 0 < p ≤ 1 |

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
For discrete laws, `quantile(q)` returns the first support point k with
CDF(k) ≥ q. Similarly `isf(q)` finds the first point with SF(k) ≤ q.
These searches compare directed values against q at its own precision.
An infinite endpoint or a required count beyond `u64` gives `Error::Overflow`.

## Fitting independent observations

Use `Normal::fit_mle(&xs, bits)`, `LogNormal::fit_mle`, `Uniform::fit_mle`,
`Exponential::fit_mle` or `Gamma::fit_mle` on a slice of finite `Float` values.
The fitted normal uses the population divisor n. The uniform fit rounds
outward to include every observation. The gamma fit solves the profile
equation for shape, then divides the sample mean by that shape to get scale.

For counts use `Poisson::fit_mle(&counts, bits)`,
`Binomial::fit_mle(trials, &counts, bits)` or
`NegativeBinomial::fit_mle(shape, &counts, bits)` with a slice of `u64`.
The last method holds shape fixed and estimates the success probability.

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
