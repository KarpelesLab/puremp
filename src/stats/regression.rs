//! Regression on centered and scaled columns with an automatic intercept.
use super::*;
use crate::{
    Matrix,
    linalg::{Qr, cholesky},
};
use alloc::vec;

struct Design {
    x: Matrix<Float>,
    means: Vec<Float>,
    scales: Vec<Float>,
}

type M = Matrix<Float>;

impl Design {
    fn new<const PAR: bool>(xs: &M, ys: &[Float], bits: u64) -> Result<(Self, Qr, u64)> {
        let (n, d) = (xs.rows(), xs.cols());
        if n <= d || d == 0 || n != ys.len() {
            return Err(Error::Domain);
        }
        let w = working(bits, xs.as_slice().iter().chain(ys))?.max(96);
        let mut x = M::filled(num(1, w), n, d + 1);
        let mut means = Vec::with_capacity(d);
        let mut scales = Vec::with_capacity(d);
        for j in 0..d {
            let column: Vec<_> = (0..n).map(|i| xs.get(i, j).clone()).collect();
            let mu = average(&column, w)?;
            let mut values = Vec::with_capacity(n);
            let mut scale = Float::zero(w);
            for value in centered(&column, w)? {
                if value.abs() > scale {
                    scale = value.abs();
                }
                values.push(value);
            }
            if scale.is_zero() {
                return Err(Error::Domain);
            }
            for (i, v) in values.into_iter().enumerate() {
                x.set(i, j + 1, v.checked_div(&scale, w, Nearest)?);
            }
            means.push(mu);
            scales.push(scale);
        }
        let qr = multivariate::rank_qr::<PAR>(&x, w)?;
        Ok((Self { x, means, scales }, qr, w))
    }

    fn coefficients(
        &self,
        offset: &Float,
        beta: &[Float],
        bits: u64,
        w: u64,
    ) -> Result<(Float, Vec<Float>)> {
        let mut slopes: Vec<_> = beta[1..]
            .iter()
            .zip(&self.scales)
            .map(|(b, s)| b.checked_div(s, w, Nearest))
            .collect::<Result<_>>()?;
        let mut x: Vec<_> = self.means.iter().map(Float::neg).collect();
        x.push(num(1, 1));
        slopes.push(offset.clone());
        let intercept = Float::checked_dot(&x, &slopes, bits, Nearest)?;
        slopes.pop();
        for b in &mut slopes {
            *b = b.checked_round(bits, Nearest)?;
        }
        Ok((intercept, slopes))
    }
}

fn predict(x: &[Float], coefficients: &[Float], intercept: &Float, bits: u64) -> Result<Float> {
    if x.len() != coefficients.len() {
        return Err(Error::Domain);
    }
    working(bits, x.iter().chain(coefficients).chain([intercept]))?;
    let mut augmented = x.to_vec();
    augmented.push(num(1, 1));
    let mut params = coefficients.to_vec();
    params.push(intercept.clone());
    Float::checked_dot(&augmented, &params, bits, Nearest)
}

/// Ordinary least squares with multiple predictors and a fitted intercept.
#[derive(Clone, Debug, PartialEq)]
pub struct MultipleLinearRegression {
    /// Fitted value when all predictors are zero.
    pub intercept: Float,
    /// Slopes in the order of the input columns.
    pub coefficients: Vec<Float>,
    /// Fraction of centered response variation explained by the fit.
    /// Defined as one for an exactly constant response.
    pub r_squared: Float,
    /// Sum of squared residuals before rounding the coefficients.
    pub residual_sum_squares: Float,
}

impl MultipleLinearRegression {
    /// Predicts from the stored coefficients with one final rounding.
    pub fn predict(&self, x: &[Float], bits: u64) -> Result<Float> {
        predict(x, &self.coefficients, &self.intercept, bits)
    }
}

/// Ordinary least squares by thin Householder QR. Each predictor row
/// corresponds to one response. Omit the column of ones. Requires at least
/// one predictor, more rows than predictors and full numerical column rank
/// after centering. An unresolved pivot returns [`Error::Domain`].
pub fn multiple_linear_regression(
    predictors: &M,
    response: &[Float],
    bits: u64,
) -> Result<MultipleLinearRegression> {
    multiple_linear_regression_impl::<false>(predictors, response, bits)
}

/// Parallel [`multiple_linear_regression`] using concurrent
/// QR factorization and residual evaluations.
#[cfg(feature = "parallel")]
pub fn multiple_linear_regression_parallel(
    predictors: &M,
    response: &[Float],
    bits: u64,
) -> Result<MultipleLinearRegression> {
    multiple_linear_regression_impl::<true>(predictors, response, bits)
}

fn multiple_linear_regression_impl<const PAR: bool>(
    predictors: &M,
    response: &[Float],
    bits: u64,
) -> Result<MultipleLinearRegression> {
    let (design, qr, w) = Design::new::<PAR>(predictors, response, bits)?;
    let d = design.x.cols();
    let y: Vec<_> = centered(response, w)?.collect();
    let qt = qr.q.transpose();
    let mut beta = vec![Float::zero(w); d];
    for i in (1..d).rev() {
        let mut v = Float::checked_dot(
            &qt.as_slice()[i * y.len()..(i + 1) * y.len()],
            &y,
            w,
            Nearest,
        )?;
        for (j, b) in beta.iter().enumerate().skip(i + 1) {
            v = qr.r.get(i, j).neg().checked_fma(b, &v, w, Nearest)?;
        }
        beta[i] = v.checked_div(qr.r.get(i, i), w, Nearest)?;
    }
    let (intercept, coefficients) = design.coefficients(&average(response, w)?, &beta, bits, w)?;
    let residual = rows::<PAR, _>(y.len(), 256, |i| {
        let row = &design.x.as_slice()[i * d..(i + 1) * d];
        y[i].checked_sub(&Float::checked_dot(row, &beta, w, Nearest)?, w, Nearest)
    })?;
    let rss = Float::checked_dot(&residual, &residual, w, Nearest)?;
    let total = Float::checked_dot(&y, &y, w, Nearest)?;
    let r_squared = if total.is_zero() {
        num(1, bits)
    } else if rss >= total {
        Float::zero(bits)
    } else {
        (&total - &rss).checked_div(&total, bits, Nearest)?
    };
    Ok(MultipleLinearRegression {
        intercept,
        coefficients,
        r_squared,
        residual_sum_squares: rss.checked_round(bits, Nearest)?,
    })
}

/// Unpenalized binary logistic regression with a fitted intercept.
#[derive(Clone, Debug, PartialEq)]
pub struct LogisticRegression {
    /// Log odds of success at zero predictors.
    pub intercept: Float,
    /// Log odds coefficients in input column order.
    pub coefficients: Vec<Float>,
    /// Log likelihood before output rounding.
    pub log_likelihood: Float,
    /// Number of Newton steps attempted, including the final small step.
    pub iterations: usize,
}

impl LogisticRegression {
    /// Predicted probability of a one response.
    pub fn predict(&self, x: &[Float], bits: u64) -> Result<Float> {
        let w = working(
            bits,
            x.iter().chain(&self.coefficients).chain([&self.intercept]),
        )?;
        let z = predict(x, &self.coefficients, &self.intercept, w)?;
        let e = z.abs().neg().checked_exp(w, Nearest)?;
        let one = num(1, w);
        let a = if z.is_sign_negative() { &e } else { &one };
        a.checked_div(&(&one + &e), bits, Nearest)
    }
}

struct Likelihood {
    loss: Float,
    score: Vec<Float>,
    weights: Vec<Float>,
}

// Values are collected in observation order. Each subsequent sum
// sees exactly the same rounded terms as the serial solver.
fn rows<const PAR: bool, T: Send>(
    n: usize,
    grain: usize,
    f: impl Fn(usize) -> Result<T> + Sync,
) -> Result<Vec<T>> {
    #[cfg(feature = "parallel")]
    if PAR && crate::parallel::workers(n, grain) > 1 {
        return crate::parallel::map_indices(n, grain, f)
            .into_iter()
            .collect();
    }
    #[cfg(not(feature = "parallel"))]
    let _ = grain;
    (0..n).map(f).collect()
}

impl Likelihood {
    fn evaluate<const PAR: bool>(x: &M, y: &[Float], beta: &[Float], w: u64) -> Result<Self> {
        let mut loss = Vec::with_capacity(y.len());
        let mut score = Vec::with_capacity(y.len());
        let mut weights = Vec::with_capacity(y.len());
        let one = num(1, w);
        let term = |i: usize| -> Result<_> {
            let row = &x.as_slice()[i * beta.len()..(i + 1) * beta.len()];
            let yi = &y[i];
            // Work with the signed margin and exp(-|z|). Avoid the
            // subtraction 1−sigmoid(z) near a confident classification.
            let z = Float::checked_dot(row, beta, w, Nearest)?;
            let wrong = yi.is_zero() != z.is_sign_negative();
            let e = z.abs().neg().checked_exp(w, Nearest)?;
            let denom = &one + &e;
            let v = e.checked_log1p(w, Nearest)?;
            let loss = if wrong { v + z.abs() } else { v };
            let magnitude = if wrong { &one } else { &e } / &denom;
            let score = if yi.is_zero() { -magnitude } else { magnitude };
            Ok((loss, score, e / (&denom * &denom)))
        };
        let mut push = |(l, s, w)| {
            loss.push(l);
            score.push(s);
            weights.push(w);
        };
        #[cfg(feature = "parallel")]
        let parallel = PAR && crate::parallel::workers(y.len(), 32) > 1;
        #[cfg(not(feature = "parallel"))]
        let parallel = false;
        if parallel {
            for item in rows::<PAR, _>(y.len(), 32, term)? {
                push(item);
            }
        } else {
            for i in 0..y.len() {
                push(term(i)?);
            }
        }
        Ok(Self {
            loss: Float::checked_sum(&loss, w, Nearest)?,
            score,
            weights,
        })
    }

    fn step(&self, xt: &M, w: u64) -> Result<Vec<Float>> {
        let d = xt.rows();
        let n = xt.cols();
        let col = |j: usize| &xt.as_slice()[j * n..(j + 1) * n];
        let mut g = Vec::with_capacity(d);
        let mut h = M::filled(Float::zero(w), d, d);
        for i in 0..d {
            g.push(Float::checked_dot(col(i), &self.score, w, Nearest)?);
            let weighted: Vec<_> = col(i)
                .iter()
                .zip(&self.weights)
                .map(|(a, b)| a * b)
                .collect();
            for j in 0..=i {
                let v = Float::checked_dot(&weighted, col(j), w, Nearest)?;
                h.set(i, j, v.clone());
                h.set(j, i, v);
            }
        }
        cholesky(&h, w)
            .map_err(|e| {
                if e == Error::Domain {
                    Error::NoConvergence
                } else {
                    e
                }
            })?
            .solve(&g, w)
    }
}

/// Fits a two-class logistic model by damped Newton iteration. Each row
/// contains predictors only, and each response must be exactly zero or one.
/// Requires both classes and the design conditions of [`multiple_linear_regression`].
/// Perfectly or partially separated data need not have a finite maximum.
/// An unresolved information matrix, failed line search or exhausted
/// `max_iterations` returns [`Error::NoConvergence`].
pub fn logistic_regression(
    predictors: &M,
    response: &[Float],
    bits: u64,
    max_iterations: usize,
) -> Result<LogisticRegression> {
    logistic_regression_impl::<false>(predictors, response, bits, max_iterations)
}

/// Parallel [`logistic_regression`] using concurrent
/// QR factorization and independent observation likelihoods.
#[cfg(feature = "parallel")]
pub fn logistic_regression_parallel(
    predictors: &M,
    response: &[Float],
    bits: u64,
    max_iterations: usize,
) -> Result<LogisticRegression> {
    logistic_regression_impl::<true>(predictors, response, bits, max_iterations)
}

fn logistic_regression_impl<const PAR: bool>(
    predictors: &M,
    response: &[Float],
    bits: u64,
    max_iterations: usize,
) -> Result<LogisticRegression> {
    let (design, _, w) = Design::new::<PAR>(predictors, response, bits)?;
    let one = num(1, w);
    let zeros = response.iter().filter(|y| y.is_zero()).count();
    if zeros == 0 || zeros == response.len() || response.iter().any(|y| !y.is_zero() && y != &one) {
        return Err(Error::Domain);
    }
    let xt = design.x.transpose();
    let mut beta = vec![Float::zero(w); xt.rows()];
    let mut state = Likelihood::evaluate::<PAR>(&design.x, response, &beta, w)?;
    let tolerance = one.checked_ldexp(-(bits as i64) - 8)?;
    for iterations in 1..=max_iterations {
        let direction = state.step(&xt, w)?;
        if beta
            .iter()
            .zip(&direction)
            .all(|(x, d)| d.abs() <= (&one + x.abs()) * &tolerance)
        {
            let (intercept, coefficients) = design.coefficients(&beta[0], &beta, bits, w)?;
            return Ok(LogisticRegression {
                intercept,
                coefficients,
                log_likelihood: state.loss.neg().checked_round(bits, Nearest)?,
                iterations,
            });
        }
        let mut scale = one.clone();
        let mut accepted = None;
        for _ in 0..32 {
            let next: Vec<_> = beta
                .iter()
                .zip(&direction)
                .map(|(x, d)| d.checked_fma(&scale, x, w, Nearest))
                .collect::<Result<_>>()?;
            let candidate = Likelihood::evaluate::<PAR>(&design.x, response, &next, w)?;
            if candidate.loss <= &state.loss + (&state.loss + &one).checked_ldexp(8 - w as i64)? {
                accepted = Some((next, candidate));
                break;
            }
            scale = scale.checked_ldexp(-1)?;
        }
        (beta, state) = accepted.ok_or(Error::NoConvergence)?;
    }
    Err(Error::NoConvergence)
}
