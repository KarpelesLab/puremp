//! Classical weights with real exponents.
use super::*;

impl GaussRule {
    /// Generalized Gauss–Laguerre for ∫₀^∞ f(x) x^α exp(−x) dx.
    /// Requires finite α > −1. The weights sum to Γ(α+1).
    /// For a normalized expectation use [`Self::gamma`] with shape α+1.
    ///
    /// ```
    /// use puremp::{Float, GaussRule, RoundingMode::Nearest};
    /// let f = |x| Float::from_f64(x, 96, Nearest);
    /// let rule = GaussRule::generalized_laguerre(4, &f(2.), 96)?;
    /// assert_eq!(rule.integrate(|x| x * x)?, f(24.));
    /// # Ok::<(), puremp::Error>(())
    /// ```
    pub fn generalized_laguerre(order: usize, alpha: &Float, precision: u64) -> Result<Self> {
        check(alpha)?;
        if alpha.is_zero() {
            return Self::laguerre(order, precision);
        }
        let w = working(order, precision, alpha.precision())?;
        let shape = alpha.checked_add(&number(1, w), w, Nearest)?;
        positive(&shape)?;
        let mass = shape.checked_gamma(w, Nearest)?;
        Self::laguerre_rule(order, &shape, mass, precision)
    }

    /// Gauss–Jacobi for ∫₋₁¹ f(x) (1−x)^α (1+x)^β dx.
    /// Both exponents must be finite and strictly greater than −1.
    /// The weights sum to 2^(α+β+1) B(α+1,β+1). For the corresponding
    /// expectation on `[0,1]` use [`Self::beta`] with shapes β+1 and α+1.
    ///
    /// Equal exponents give exactly mirrored nodes and weights.
    /// The construction uses extra precision for large exponents because
    /// the logarithms in the total mass can nearly cancel.
    ///
    /// ```
    /// use puremp::{Float, GaussRule, RoundingMode::Nearest};
    /// let f = |x| Float::from_f64(x, 96, Nearest);
    /// // The weight 1+x puts more mass on the positive half.
    /// let rule = GaussRule::jacobi(5, &f(0.), &f(1.), 96)?;
    /// assert_eq!(rule.integrate(|x| x.clone())?, f(2.) / f(3.));
    /// # Ok::<(), puremp::Error>(())
    /// ```
    pub fn jacobi(order: usize, alpha: &Float, beta: &Float, precision: u64) -> Result<Self> {
        if precision == 0 || order == 0 {
            return Err(Error::Domain);
        }
        let mut extra = 0;
        for x in [alpha, beta] {
            check(x)?;
            if x <= &-number(1, 1) {
                return Err(Error::Domain);
            }
            if let Some(e) = x.exponent() {
                extra = extra.max((i128::from(e) + i128::from(x.precision())).max(0) as u64);
            }
        }
        if alpha.is_zero() && beta.is_zero() {
            return Self::legendre(order, precision);
        }
        let bits = precision.checked_add(extra).ok_or(Error::Overflow)?;
        let w = working(order, bits, alpha.precision().max(beta.precision()))?;
        let one = number(1, w);
        let a = alpha.checked_add(&one, w, Nearest)?;
        let b = beta.checked_add(&one, w, Nearest)?;
        let h = &a + &b;
        // Combine logs before exponentiation. The beta factor alone
        // can underflow even when the product is quite moderate.
        let la = a.checked_ln_gamma(w, Nearest)?;
        let lb = if a == b {
            la.clone()
        } else {
            b.checked_ln_gamma(w, Nearest)?
        };
        let log_mass = Float::checked_sum(
            &[
                la,
                lb,
                -h.checked_ln_gamma(w, Nearest)?,
                (&h - &one) * Float::checked_ln2(w, Nearest)?,
            ],
            w,
            Nearest,
        )?;
        let mass = log_mass.checked_exp(w, Nearest)?;

        // Orthonormal Jacobi recurrence. Keep all factors positive
        // and cancel h−1 analytically at k=1 (including h=1).
        let square = |k: usize| {
            if k == 1 {
                let den = &h * &h * (&h + &one);
                return (&a * &b).ldexp(2).checked_div(&den, w, Nearest);
            }
            let mid = &h + number(2 * k - 2, w);
            let den = &mid * &mid * (&mid - &one) * (&mid + &one);
            let prev = number(k - 1, w);
            let num = number(k, w) * (&a + &prev) * (&b + &prev) * (&h + number(k - 2, w));
            num.ldexp(2).checked_div(&den, w, Nearest)
        };
        let rule = if alpha == beta {
            Self::symmetric(order, precision, mass, square)?
        } else {
            let mut d = buffer(order)?;
            let mut e = buffer(order - 1)?;
            let delta = beta.checked_sub(alpha, w, Nearest)?;
            d.push(delta.checked_div(&h, w, Nearest)?);
            let diff = delta * alpha.checked_add(beta, w, Nearest)?;
            for k in 1..order {
                let mid = &h + number(2 * k - 2, w);
                let den = &mid * (&h + number(2 * k, w));
                d.push(diff.checked_div(&den, w, Nearest)?);
                e.push(square(k)?.checked_sqrt(w, Nearest)?);
            }
            Self::build(d, e, mass, precision, false)?
        };
        if rule.nodes[order - 1] >= one || rule.nodes[0] <= -one {
            return Err(Error::NoConvergence);
        }
        Ok(rule)
    }
}
