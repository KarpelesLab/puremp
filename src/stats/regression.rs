//! Regression on centered and scaled columns with an automatic intercept.
use super::*;
use crate::{
    FloatScratch, Matrix,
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
                if value.cmp_abs(&scale).is_some_and(|order| order.is_gt()) {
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

// Round the affine predictor once, adding the intercept to the same
// exact dot product. A nonlinear link needs guard bits for this step.
fn predictor(
    x: &[Float],
    coefficients: &[Float],
    intercept: &Float,
    bits: u64,
    guarded: bool,
) -> Result<Float> {
    if x.len() != coefficients.len() {
        return Err(Error::Domain);
    }
    let w = working(bits, x.iter().chain(coefficients).chain([intercept]))?;
    let p = if guarded { w } else { bits };
    if let ([x], [b]) = (x, coefficients) {
        return x.checked_fma(b, intercept, p, Nearest);
    }
    let one = num(1, 1);
    let augmented: Vec<_> = x.iter().chain([&one]).collect();
    let params: Vec<_> = coefficients.iter().chain([intercept]).collect();
    Float::reduce(&augmented, Some(&params), p, Nearest, true).map(|r| r.0)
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
        predictor(x, &self.coefficients, &self.intercept, bits, false)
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
    fn margin(&self, x: &[Float], bits: u64) -> Result<Float> {
        predictor(x, &self.coefficients, &self.intercept, bits, true)
    }

    /// Log odds of a one response, from the stored coefficients with
    /// one final rounding. Also called the linear predictor.
    pub fn predict_log_odds(&self, x: &[Float], bits: u64) -> Result<Float> {
        predictor(x, &self.coefficients, &self.intercept, bits, false)
    }

    /// Predicted probability of a one response.
    pub fn predict(&self, x: &[Float], bits: u64) -> Result<Float> {
        self.margin(x, bits)?.checked_sigmoid(bits, Nearest)
    }

    /// Predicted probabilities in (class zero, class one) order. Both
    /// tails use the same guarded linear predictor and are evaluated
    /// independently so a small probability survives rounding of the
    /// other probability to one.
    pub fn predict_probabilities(&self, x: &[Float], bits: u64) -> Result<(Float, Float)> {
        let z = self.margin(x, bits)?;
        Ok((
            z.neg().checked_sigmoid(bits, Nearest)?,
            z.checked_sigmoid(bits, Nearest)?,
        ))
    }

    /// Log probability of the requested outcome, with `success = true`
    /// for class one. Evaluates the log probability directly, even if
    /// the underlying probability would underflow.
    pub fn predict_log_probability(&self, x: &[Float], success: bool, bits: u64) -> Result<Float> {
        let mut z = self.margin(x, bits)?;
        if !success {
            z.neg_assign();
        }
        z.checked_log_sigmoid(bits, Nearest)
    }

    /// Predicted log probabilities in (class zero, class one) order.
    /// Returns an error if either result cannot be represented. To
    /// evaluate just one outcome use [`Self::predict_log_probability`].
    pub fn predict_log_probabilities(&self, x: &[Float], bits: u64) -> Result<(Float, Float)> {
        let z = self.margin(x, bits)?;
        Ok((
            z.neg().checked_log_sigmoid(bits, Nearest)?,
            z.checked_log_sigmoid(bits, Nearest)?,
        ))
    }
}

// Repeated feature rows and outcomes have identical likelihood terms
// at every step. Keep a representative of each distinct observation
// and expand the rounded terms in input order before any reductions.
struct Groups {
    representatives: Vec<usize>,
    index: Vec<usize>,
}

impl Groups {
    fn repeated(x: &M, y: &[Float]) -> Option<Self> {
        let n = y.len();
        let d = x.cols();
        let row = |i: usize| &x.as_slice()[i * d..(i + 1) * d];
        let mut sorted: Vec<_> = (0..n).collect();
        // The design and binary responses are finite. Signed zeros
        // yield the same probability, score, loss and curvature.
        sorted.sort_unstable_by(|&a, &b| {
            row(a)
                .partial_cmp(row(b))
                .unwrap()
                .then_with(|| y[a].is_zero().cmp(&y[b].is_zero()))
        });
        let mut index = vec![0; n];
        let mut representatives = Vec::new();
        for group in sorted.chunk_by(|&a, &b| y[a].is_zero() == y[b].is_zero() && row(a) == row(b))
        {
            // Avoid a second vector of triples for mostly unique rows.
            if representatives.len() >= n / 2 {
                return None;
            }
            for &i in group {
                index[i] = representatives.len();
            }
            representatives.push(group[0]);
        }
        Some(Self {
            representatives,
            index,
        })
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
    // At the initial zero coefficients all observations have probability
    // 1/2, curvature 1/4 and the same rounded negative log likelihood.
    fn initial(y: &[Float], w: u64) -> Result<Self> {
        let h = half(w);
        let loss = Float::checked_ln2(w, Nearest)?.checked_mul(&num(y.len(), w), w, Nearest)?;
        let score = y
            .iter()
            .map(|v| if v.is_zero() { h.neg() } else { h.clone() })
            .collect();
        let weights = vec![h.ldexp(-1); y.len()];
        Ok(Self {
            loss,
            score,
            weights,
        })
    }

    fn evaluate<const PAR: bool>(
        x: &M,
        y: &[Float],
        beta: &[Float],
        w: u64,
        groups: Option<&Groups>,
    ) -> Result<Self> {
        let mut loss = Vec::with_capacity(y.len());
        let mut score = Vec::with_capacity(y.len());
        let mut weights = Vec::with_capacity(y.len());
        let one = num(1, w);
        let term = |i: usize| -> Result<_> {
            let row = &x.as_slice()[i * beta.len()..(i + 1) * beta.len()];
            let yi = &y[i];
            // Work with the signed margin and exp(-|z|). Avoid the
            // subtraction 1−sigmoid(z) near a confident classification.
            let mut z = Float::checked_dot(row, beta, w, Nearest)?;
            let wrong = yi.is_zero() != z.is_sign_negative();
            if !z.is_sign_negative() {
                z.neg_assign();
            }
            let e = z.checked_exp(w, Nearest)?;
            let denom = &one + &e;
            let v = e.checked_log1p(w, Nearest)?;
            let loss = if wrong { v - z } else { v };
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
        if let Some(groups) = groups {
            let terms = rows::<PAR, _>(groups.representatives.len(), 32, |i| {
                term(groups.representatives[i])
            })?;
            for &i in &groups.index {
                push(terms[i].clone());
            }
        } else if parallel {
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
        // The intercept column consists entirely of ones. Its terms
        // are exact sums. Reuse the weighted column and product buffers
        // for every other column, keeping the previous rounding order.
        g.push(Float::checked_sum(&self.score, w, Nearest)?);
        h.set(0, 0, Float::checked_sum(&self.weights, w, Nearest)?);
        let mut weighted = vec![Float::zero(w); n];
        let mut scratch = FloatScratch::new();
        let mut v = Float::zero(w);
        for i in 1..d {
            g.push(Float::checked_dot(col(i), &self.score, w, Nearest)?);
            for ((out, a), b) in weighted.iter_mut().zip(col(i)).zip(&self.weights) {
                scratch.mul_into(out, a, b, Nearest)?;
            }
            for j in 0..=i {
                if j == 0 {
                    scratch.sum_into(&mut v, &weighted, Nearest)?;
                } else {
                    scratch.dot_into(&mut v, &weighted, col(j), Nearest)?;
                }
                h.set(i, j, v.clone());
                if i != j {
                    h.set(j, i, v.clone());
                }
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
    let groups = Groups::repeated(&design.x, response);
    let mut state = Likelihood::initial(response, w)?;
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
            let candidate =
                Likelihood::evaluate::<PAR>(&design.x, response, &next, w, groups.as_ref())?;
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

#[test]
fn repeated_rows_keep_observation_rounding_and_order() {
    let w = 165;
    let n = 128;
    let mut values = Vec::new();
    let mut y = Vec::new();
    for i in 0..n {
        values.push(num(1, w));
        let z = num((i * 11) % 5, w);
        values.push(if i % 3 == 0 { z.neg() } else { z });
        y.push(num(i % 2, w));
    }
    let x = M::new(n, 2, values);
    let groups = Groups::repeated(&x, &y).unwrap();
    assert!(groups.representatives.len() < n / 4);
    for scale in [0, 1, 400] {
        let beta = [num(scale, w), num(scale * 2, w).neg()];
        let direct = Likelihood::evaluate::<false>(&x, &y, &beta, w, None).unwrap();
        let grouped = Likelihood::evaluate::<false>(&x, &y, &beta, w, Some(&groups)).unwrap();
        assert_eq!(grouped.loss, direct.loss);
        assert_eq!(grouped.score, direct.score);
        assert_eq!(grouped.weights, direct.weights);
        if scale == 0 {
            let initial = Likelihood::initial(&y, w).unwrap();
            assert_eq!(initial.loss, direct.loss);
            assert_eq!(initial.score, direct.score);
            assert_eq!(initial.weights, direct.weights);
        }
    }
}
