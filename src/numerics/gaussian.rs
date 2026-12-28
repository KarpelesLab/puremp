//! Fixed-order quadrature for positive measures.
use super::{Evaluation, optimize::check};
use crate::{Error, Float, Int, Result, RoundingMode::Nearest, tridiagonal::diagonalize};
use alloc::vec::Vec;

// Mapping a node from [-1,1] to a narrow interval far from zero can
// discard most bits of its offset. Add the gap in binary exponents to
// the requested precision before applying the usual guard bits.
pub(super) fn mapping_bits(a: &Float, b: &Float, precision: u64) -> Result<u64> {
    check(a)?;
    check(b)?;
    if a >= b || precision == 0 {
        return Err(Error::Domain);
    }
    let top = |x: &Float| {
        x.exponent()
            .map(|e| i128::from(e) + i128::from(x.precision()))
    };
    let span = b.checked_sub(a, 64, Nearest)?;
    let loss = top(a).max(top(b)).unwrap() - top(&span).unwrap();
    let bits = precision
        .checked_add(loss.max(0) as u64)
        .ok_or(Error::Overflow)?;
    Ok(bits.max(a.precision()).max(b.precision()))
}

fn working(order: usize, precision: u64, input_bits: u64) -> Result<u64> {
    if order == 0 || precision == 0 {
        return Err(Error::Domain);
    }
    let guard = 48 + 2 * u64::from(usize::BITS - order.leading_zeros());
    let w = precision
        .max(input_bits)
        .checked_add(guard)
        .ok_or(Error::Overflow)?;
    if w >= 1 << 30 {
        return Err(Error::ResourceLimit);
    }
    Ok(w)
}

fn number(n: usize, w: u64) -> Float {
    Float::from_int(&Int::from(n), w, Nearest)
}

fn buffer(n: usize) -> Result<Vec<Float>> {
    let mut values = Vec::new();
    values
        .try_reserve_exact(n)
        .map_err(|_| Error::ResourceLimit)?;
    Ok(values)
}

#[derive(Clone, Copy, PartialEq)]
enum Endpoints {
    Neither,
    Left,
    Both,
}

/// Reusable Gaussian quadrature with `order` nodes and positive weights.
/// A rule evaluates the unweighted part of the integrand at each node.
/// The weight function and its normalization are already in the rule.
///
/// In exact arithmetic, an n-point Gaussian rule integrates polynomials
/// through degree 2n−1 exactly. Each prescribed endpoint (Radau or
/// Lobatto) lowers this degree by one. The nodes and weights have guard
/// bits and the final weighted sum rounds once to `precision` bits. This
/// does not certify the integral. Compare orders to check discretization
/// error and increase precision to check rounding or cancellation.
///
/// All constructors need positive order and precision. Zero gives
/// [`Error::Domain`]. Working precision of 2³⁰ bits or more or unrepresentable
/// storage gives [`Error::ResourceLimit`]. Scalar errors propagate. Unresolved
/// nodes, weights or eigenvalues give [`Error::NoConvergence`].
///
/// ```
/// use puremp::{Float, GaussRule, RoundingMode::Nearest};
/// let rule = GaussRule::standard_normal(4, 128)?;
/// let fourth = rule.integrate(|x| { let y = x * x; &y * &y })?;
/// assert_eq!(fourth, Float::from_f64(3., 128, Nearest));
/// # Ok::<(), puremp::Error>(())
/// ```
#[derive(Clone, Debug, PartialEq)]
pub struct GaussRule {
    nodes: Vec<Float>,
    weights: Vec<Float>,
    precision: u64,
}

impl GaussRule {
    /// Number of nodes, also the number of callback invocations on success.
    pub fn order(&self) -> usize {
        self.nodes.len()
    }

    /// Output precision of a weighted sum, in bits.
    pub fn precision(&self) -> u64 {
        self.precision
    }

    /// Ascending abscissas, including guard bits. Use `x.precision()`
    /// inside the callback to preserve this precision.
    pub fn nodes(&self) -> &[Float] {
        &self.nodes
    }

    /// Positive quadrature weights in node order, including guard bits.
    pub fn weights(&self) -> &[Float] {
        &self.weights
    }

    /// Apply the rule to one finite function value per node, in order.
    /// A length mismatch or nonfinite value gives [`Error::Domain`].
    pub fn integrate_values(&self, values: &[Float]) -> Result<Float> {
        Float::checked_dot(&self.weights, values, self.precision, Nearest)
    }

    /// Evaluate in ascending node order. A callback can return a [`Float`]
    /// or a [`crate::Result`] and the first error stops evaluation.
    pub fn integrate<T: Evaluation<Float>>(&self, mut f: impl FnMut(&Float) -> T) -> Result<Float> {
        let mut values = buffer(self.order())?;
        for x in &self.nodes {
            values.push(sample(f(x))?);
        }
        self.integrate_values(&values)
    }

    /// As [`Self::integrate`], with concurrent evaluations and identical
    /// rounding for deterministic callbacks. Later callbacks can run after
    /// an error. Errors are reported in ascending node order.
    #[cfg(feature = "parallel")]
    pub fn integrate_parallel<T: Evaluation<Float>>(
        &self,
        f: impl Fn(&Float) -> T + Sync,
    ) -> Result<Float> {
        let values = crate::parallel::try_map(&self.nodes, |x| sample(f(x)))?;
        self.integrate_values(&values)
    }

    /// Gauss–Legendre for ∫₋₁¹ f(x) dx.
    pub fn legendre(order: usize, precision: u64) -> Result<Self> {
        Self::legendre_at(
            order,
            precision,
            working(order, precision, 0)?,
            Endpoints::Neither,
        )
    }

    /// Gauss–Radau for ∫₋₁¹ f(x) dx with the left endpoint fixed.
    /// Exact through degree 2n−2 in exact arithmetic. To prescribe the
    /// right endpoint instead, evaluate the reflected function f(−x).
    pub fn radau(order: usize, precision: u64) -> Result<Self> {
        Self::legendre_at(
            order,
            precision,
            working(order, precision, 0)?,
            Endpoints::Left,
        )
    }

    /// Gauss–Lobatto for ∫₋₁¹ f(x) dx including both endpoints. Requires
    /// at least two nodes. Exact through degree 2n−3 in exact arithmetic.
    /// Orders two and three give the trapezoidal and Simpson rules.
    pub fn lobatto(order: usize, precision: u64) -> Result<Self> {
        Self::legendre_at(
            order,
            precision,
            working(order, precision, 0)?,
            Endpoints::Both,
        )
    }

    fn legendre_at(n: usize, p: u64, w: u64, ends: Endpoints) -> Result<Self> {
        if ends == Endpoints::Both && n < 2 {
            return Err(Error::Domain);
        }
        let mut d = buffer(n)?;
        d.resize_with(n, || Float::zero(w));
        let mut e = buffer(n - 1)?;
        // Prescribe roots of the characteristic polynomial at ±1 by
        // changing only the last row and column of the Jacobi matrix.
        // The ratio of consecutive monic Legendre polynomials at 1
        // is Pₖ(1)/Pₖ₋₁(1) = k/(2k−1), with opposite sign at −1.
        if ends == Endpoints::Left {
            d[n - 1] = -number(n, w).checked_div(&number(2 * n - 1, w), w, Nearest)?;
        }
        for k in 1..n {
            let t = number(k, w);
            e.push(if ends == Endpoints::Both && k == n - 1 {
                t.checked_div(&number(2 * k - 1, w), w, Nearest)?
                    .checked_sqrt(w, Nearest)?
            } else {
                let den = (&t * &t).ldexp(2) - number(1, w);
                t.checked_div(&den.checked_sqrt(w, Nearest)?, w, Nearest)?
            });
        }
        let mut rule = Self::build(d, e, number(2, w), p, ends != Endpoints::Left)?;
        // Use the prescribed abscissas exactly, even for callbacks that
        // distinguish an endpoint from its floating-point neighbors.
        if ends != Endpoints::Neither {
            let m = if ends == Endpoints::Both { n - 1 } else { n };
            rule.nodes[0] = -number(1, w);
            rule.weights[0] =
                number(2, w).checked_div(&(number(n, w) * number(m, w)), w, Nearest)?;
            if ends == Endpoints::Both {
                rule.nodes[n - 1] = number(1, w);
                rule.weights[n - 1] = rule.weights[0].clone();
            }
        }
        rule.validated()
    }

    /// Gauss–Legendre mapped to a finite interval `a < b`. All nodes are
    /// strictly interior. The weights include the interval's half-length.
    pub fn legendre_on(order: usize, a: &Float, b: &Float, precision: u64) -> Result<Self> {
        Self::mapped(order, a, b, precision, Endpoints::Neither)
    }

    /// Gauss–Radau on `[a,b]` for finite `a < b`. Includes `a` and excludes `b`.
    pub fn radau_on(order: usize, a: &Float, b: &Float, precision: u64) -> Result<Self> {
        Self::mapped(order, a, b, precision, Endpoints::Left)
    }

    /// Gauss–Lobatto on `[a,b]` for finite `a < b`, including both endpoints.
    ///
    /// ```
    /// use puremp::{Float, GaussRule, RoundingMode::Nearest};
    /// let f = |x| Float::from_f64(x, 96, Nearest);
    /// let rule = GaussRule::lobatto_on(3, &f(0.), &f(2.), 96)?;
    /// assert_eq!(rule.nodes(), [f(0.), f(1.), f(2.)]);
    /// assert_eq!(rule.integrate(|x| x * x * x)?, f(4.));
    /// # Ok::<(), puremp::Error>(())
    /// ```
    pub fn lobatto_on(order: usize, a: &Float, b: &Float, precision: u64) -> Result<Self> {
        Self::mapped(order, a, b, precision, Endpoints::Both)
    }

    fn mapped(order: usize, a: &Float, b: &Float, precision: u64, ends: Endpoints) -> Result<Self> {
        let w = working(order, precision, mapping_bits(a, b, precision)?)?;
        let mut rule = Self::legendre_at(order, precision, w, ends)?;
        let half = b.checked_sub(a, w, Nearest)?.checked_ldexp(-1)?;
        let center = a.checked_add(&half, w, Nearest)?;
        for (i, (x, weight)) in rule.nodes.iter_mut().zip(&mut rule.weights).enumerate() {
            *x = if i == 0 && ends != Endpoints::Neither {
                a.checked_round(w, Nearest)?
            } else if i == order - 1 && ends == Endpoints::Both {
                b.checked_round(w, Nearest)?
            } else {
                let node = x.checked_fma(&half, &center, w, Nearest)?;
                if &node <= a || &node >= b {
                    return Err(Error::NoConvergence);
                }
                node
            };
            *weight = weight.checked_mul(&half, w, Nearest)?;
        }
        rule.validated()
    }

    /// Gauss–Hermite for ∫ f(x) exp(−x²) dx over the entire real line.
    /// The weights sum to √π up to working precision.
    pub fn hermite(order: usize, precision: u64) -> Result<Self> {
        let w = working(order, precision, 0)?;
        let mass = Float::checked_pi(w, Nearest)?.checked_sqrt(w, Nearest)?;
        Self::symmetric(order, precision, mass, |k| {
            number(k, w).ldexp(-1).checked_sqrt(w, Nearest)
        })
    }

    /// Gaussian expectation E[f(Z)] for a standard normal Z, with total
    /// weight one. For a normal variable with mean μ and standard deviation σ, evaluate f(μ + σx).
    pub fn standard_normal(order: usize, precision: u64) -> Result<Self> {
        let w = working(order, precision, 0)?;
        Self::symmetric(order, precision, number(1, w), |k| {
            number(k, w).checked_sqrt(w, Nearest)
        })
    }

    /// Gauss–Laguerre for ∫₀^∞ f(x) exp(−x) dx.
    pub fn laguerre(order: usize, precision: u64) -> Result<Self> {
        let w = working(order, precision, 0)?;
        let mut d = buffer(order)?;
        let mut e = buffer(order - 1)?;
        d.extend((0..order).map(|k| number(2 * k + 1, w)));
        e.extend((1..order).map(|k| number(k, w)));
        let rule = Self::build(d, e, number(1, w), precision, false)?;
        if rule.nodes[0] <= Float::zero(w) {
            return Err(Error::NoConvergence);
        }
        Ok(rule)
    }

    /// Expectation under a gamma distribution with positive shape and
    /// unit scale. For scale θ use f(θx). The weights include the
    /// normalization 1/Γ(shape). Shape one gives [`Self::laguerre`].
    pub fn gamma(order: usize, shape: &Float, precision: u64) -> Result<Self> {
        positive(shape)?;
        let w = working(order, precision, shape.precision())?;
        let mut d = buffer(order)?;
        let mut e = buffer(order - 1)?;
        // The Laguerre parameter is shape - 1. Combine the integer
        // offsets first to avoid losing a small shape near zero.
        for k in 0..order {
            d.push(shape.checked_add(&number(2 * k, w), w, Nearest)?);
            if k != 0 {
                let v = shape.checked_add(&number(k - 1, w), w, Nearest)?;
                e.push((v * number(k, w)).checked_sqrt(w, Nearest)?);
            }
        }
        let rule = Self::build(d, e, number(1, w), precision, false)?;
        if rule.nodes[0] <= Float::zero(w) {
            return Err(Error::NoConvergence);
        }
        Ok(rule)
    }

    /// Expectation on (0, 1) with density proportional to
    /// `x^(alpha-1) (1-x)^(beta-1)` for strictly positive shapes.
    /// The weights include the inverse beta function. The rule uses
    /// shifted Jacobi polynomials and supports integrable singularities
    /// at either endpoint.
    ///
    /// ```
    /// use puremp::{Float, GaussRule, RoundingMode::Nearest};
    /// let f = |x| Float::from_f64(x, 96, Nearest);
    /// let b = GaussRule::beta(8, &f(0.5), &f(0.5), 96)?;
    /// assert_eq!(b.integrate(|x| x * x)?, f(0.375));
    /// # Ok::<(), puremp::Error>(())
    /// ```
    pub fn beta(order: usize, alpha: &Float, beta: &Float, precision: u64) -> Result<Self> {
        positive(alpha)?;
        positive(beta)?;
        let w = working(order, precision, alpha.precision().max(beta.precision()))?;
        let mut d = buffer(order)?;
        let mut e = buffer(order - 1)?;
        let h = alpha.checked_add(beta, w, Nearest)?;
        let mut u = alpha.checked_div(&h, w, Nearest)?;
        d.push(u.clone());
        for k in 1..order {
            // Write the Jacobi matrix as L Lᵀ. The squares of L's
            // diagonal and subdiagonal are u_k and l_k. This form has
            // positive terms even at alpha + beta = 1 and 2.
            let j = number(k, w);
            let prev = number(k - 1, w);
            let hm = &h + number(2 * k - 2, w);
            let mid = &h + number(2 * k - 1, w);
            let hp = &h + number(2 * k, w);
            let l = (&j * (beta + &prev)) / (&hm * &mid);
            e.push((&u * &l).checked_sqrt(w, Nearest)?);
            u = ((alpha + &j) * (&h + &prev)) / (&mid * hp);
            d.push(&u + l);
        }
        let one = number(1, w);
        let rule = Self::build(d, e, one.clone(), precision, false)?;
        if rule.nodes[0] <= Float::zero(w) || rule.nodes[order - 1] >= one {
            return Err(Error::NoConvergence);
        }
        Ok(rule)
    }

    /// First-kind Gauss–Chebyshev for ∫₋₁¹ f(x) / √(1−x²) dx.
    /// Explicit cosines give all nodes in linear time at fixed precision.
    pub fn chebyshev_first(order: usize, precision: u64) -> Result<Self> {
        Self::chebyshev(order, precision, false)
    }

    /// Second-kind Gauss–Chebyshev for ∫₋₁¹ f(x) √(1−x²) dx.
    /// Uses explicit sines and cosines with exact reflection symmetry.
    pub fn chebyshev_second(order: usize, precision: u64) -> Result<Self> {
        Self::chebyshev(order, precision, true)
    }

    fn chebyshev(n: usize, precision: u64, second: bool) -> Result<Self> {
        let w = working(n, precision, 0)?;
        let mut nodes = buffer(n)?;
        let mut weights = buffer(n)?;
        let den = number(n + usize::from(second), w);
        let scale = Float::checked_pi(w, Nearest)?.checked_div(&den, w, Nearest)?;
        for k in 0..n / 2 {
            let index = if second {
                number(k + 1, w)
            } else {
                number(2 * k + 1, w).ldexp(-1)
            };
            let angle = index.checked_div(&den, w, Nearest)?;
            if second {
                let (sin, cos) = angle.checked_sin_cospi(w, Nearest)?;
                nodes.push(-cos);
                weights.push(&scale * (&sin * &sin));
            } else {
                nodes.push(-angle.checked_cospi(w, Nearest)?);
                weights.push(scale.clone());
            }
        }
        if n % 2 == 1 {
            nodes.push(Float::zero(w));
            weights.push(scale);
        }
        for k in (0..n / 2).rev() {
            nodes.push(-&nodes[k]);
            weights.push(weights[k].clone());
        }
        Self {
            nodes,
            weights,
            precision,
        }
        .validated()
    }

    /// Build a Gaussian rule from a positive measure's Jacobi matrix.
    /// For orthonormal polynomials pₖ, supply the coefficients of
    /// `x pₖ = bₖ₋₁ pₖ₋₁ + aₖ pₖ + bₖ pₖ₊₁` with p₋₁ = 0.
    /// The diagonal consists of the n values a₀,…,aₙ₋₁ and the off-diagonal
    /// of b₀,…,bₙ₋₂. The mass is the integral of 1 against the measure.
    ///
    /// All entries must be finite, the mass and bₖ strictly positive, and
    /// lengths consistent, otherwise [`Error::Domain`] is returned.
    /// Construction uses the Golub–Welsch method with linear storage.
    /// Accuracy also depends on the input coefficients and eigenvalue gaps.
    pub fn from_recurrence(
        diagonal: &[Float],
        off_diagonal: &[Float],
        mass: &Float,
        precision: u64,
    ) -> Result<Self> {
        let n = diagonal.len();
        if off_diagonal.len().checked_add(1) != Some(n) {
            return Err(Error::Domain);
        }
        let mut bits = mass.precision();
        for v in diagonal.iter().chain(off_diagonal).chain([mass]) {
            check(v)?;
            bits = bits.max(v.precision());
        }
        if off_diagonal
            .iter()
            .chain([mass])
            .any(|v| v.is_zero() || v.is_sign_negative())
        {
            return Err(Error::Domain);
        }
        let w = working(n, precision, bits)?;
        let band = |xs: &[Float]| -> Result<Vec<_>> {
            xs.iter().map(|v| v.checked_round(w, Nearest)).collect()
        };
        Self::build(
            band(diagonal)?,
            band(off_diagonal)?,
            mass.checked_round(w, Nearest)?,
            precision,
            diagonal.iter().all(Float::is_zero),
        )
    }

    fn symmetric(
        n: usize,
        p: u64,
        mass: Float,
        off: impl Fn(usize) -> Result<Float>,
    ) -> Result<Self> {
        let mut d = buffer(n)?;
        d.resize_with(n, || Float::zero(mass.precision()));
        let mut e = buffer(n - 1)?;
        for k in 1..n {
            e.push(off(k)?);
        }
        Self::build(d, e, mass, p, true)
    }

    fn build(
        mut nodes: Vec<Float>,
        mut e: Vec<Float>,
        mass: Float,
        precision: u64,
        symmetric: bool,
    ) -> Result<Self> {
        let n = nodes.len();
        let w = mass.precision();
        let mut weights = buffer(n)?;
        weights.push(number(1, w));
        weights.resize_with(n, || Float::zero(w));
        // Golub–Welsch needs only the first component of each eigenvector.
        // Apply every rotation to e₁ᵀ in the same order as a full QL solve.
        diagonalize(&mut nodes, &mut e, 64, |i, c, s| {
            let (x, y) = (&weights[i], &weights[i + 1]);
            if !x.is_zero() || !y.is_zero() {
                let a = c.checked_fma(x, &s.checked_mul(y, w, Nearest)?.neg(), w, Nearest)?;
                let b = c.checked_fma(y, &s.checked_mul(x, w, Nearest)?, w, Nearest)?;
                weights[i] = a;
                weights[i + 1] = b;
            }
            Ok(())
        })?;
        let mut pairs: Vec<_> = nodes.into_iter().zip(weights).collect();
        pairs.sort_unstable_by(|a, b| a.0.partial_cmp(&b.0).unwrap());
        let (mut nodes, mut weights): (Vec<_>, Vec<_>) = pairs.into_iter().unzip();
        for z in &mut weights {
            *z = z
                .checked_mul(z, w, Nearest)?
                .checked_mul(&mass, w, Nearest)?;
        }
        if symmetric {
            // Preserve exact cancellation of odd functions.
            for i in 0..n / 2 {
                let j = n - i - 1;
                nodes[j] = nodes[j]
                    .checked_sub(&nodes[i], w, Nearest)?
                    .checked_ldexp(-1)?;
                nodes[i] = -&nodes[j];
                weights[j] = weights[j]
                    .checked_add(&weights[i], w, Nearest)?
                    .checked_ldexp(-1)?;
                weights[i] = weights[j].clone();
            }
            if n % 2 == 1 {
                nodes[n / 2] = Float::zero(w);
            }
        }
        Self {
            nodes,
            weights,
            precision,
        }
        .validated()
    }

    fn validated(self) -> Result<Self> {
        if self.nodes.windows(2).any(|pair| pair[0] >= pair[1])
            || self
                .weights
                .iter()
                .any(|v| v.is_zero() || v.is_sign_negative())
        {
            return Err(Error::NoConvergence);
        }
        Ok(self)
    }
}

fn positive(x: &Float) -> Result<()> {
    check(x)?;
    if x.is_zero() || x.is_sign_negative() {
        return Err(Error::Domain);
    }
    Ok(())
}

fn sample(value: impl Evaluation<Float>) -> Result<Float> {
    let value = value.evaluate()?;
    if value.is_finite() {
        Ok(value)
    } else {
        Err(Error::Domain)
    }
}
