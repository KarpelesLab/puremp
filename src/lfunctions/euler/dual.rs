//! Integral operations on duals and tensor products with duals.

use super::{EulerFactor, MAX_DEGREE, MAX_LIMBS, charge, newton};
use crate::{Error, Int, Limits, Rational, Result};
use alloc::{vec, vec::Vec};

const LIMIT: Limits = Limits::new(0, 1 << 24, 0);

fn quotient(x: &Int, divisor: &Int) -> Result<Int> {
    let (q, r) = x.div_rem_trunc(divisor);
    if r.is_zero() {
        Ok(q)
    } else {
        Err(Error::Domain)
    }
}

impl EulerFactor {
    /// Product of the nonzero parameters. The empty product is 1.
    pub fn determinant(&self) -> Int {
        let d = self.degree();
        let c = &self.polynomial.coeffs()[d];
        if d.is_multiple_of(2) { c.clone() } else { -c }
    }

    /// Removes a direct summand, retaining multiplicities. Returns
    /// [`Error::Domain`] if the denominator of `rhs` does not divide
    /// this denominator exactly.
    pub fn exact_quotient(&self, rhs: &Self) -> Result<Self> {
        let n = self
            .degree()
            .checked_sub(rhs.degree())
            .ok_or(Error::Domain)?;
        if rhs.degree() == 0 {
            return Ok(self.clone());
        }
        if n == 0 {
            return if self == rhs {
                Self::new(vec![Int::ONE])
            } else {
                Err(Error::Domain)
            };
        }
        let c = rhs.polynomial.coeffs();
        let mut out = Vec::with_capacity(n + 1);
        let mut remaining = MAX_LIMBS;
        for (i, x) in self.polynomial.coeffs().iter().enumerate() {
            let mut a = x.clone();
            for k in i.saturating_sub(n).max(1)..=i.min(rhs.degree()) {
                a.submul(&out[i - k], &c[k]);
            }
            if i <= n {
                charge(&mut remaining, &a)?;
                out.push(a);
            } else if !a.is_zero() {
                return Err(Error::Domain);
            }
        }
        Self::new(out)
    }

    /// Multiply the parameters by a rational number. The resulting
    /// polynomial must have integral coefficients, or the operation
    /// returns [`Error::Domain`].
    pub fn scale_parameters_rational(&self, scale: &Rational) -> Result<Self> {
        if scale.is_integer() {
            return self.scale_parameters(scale.numerator());
        }
        // The reduced denominator to power i must divide c_i. Strip it
        // before scaling by the numerator, avoiding a larger temporary.
        let mut power = Int::ONE;
        let mut out = Vec::with_capacity(self.degree() + 1);
        out.push(Int::ONE);
        for c in &self.polynomial.coeffs()[1..] {
            power = LIMIT.mul(&power, scale.denominator())?;
            out.push(quotient(c, &power)?);
        }
        Self::new(out)?.scale_parameters(scale.numerator())
    }

    /// Replace each parameter α by q/α. For q = 1 this gives the
    /// contragredient. The scaled denominator must be integral.
    /// Scaling by zero drops all parameters.
    pub fn scaled_dual(&self, q: &Int) -> Result<Self> {
        let d = self.degree();
        if d == 0 || q.is_zero() {
            return Self::new(vec![Int::ONE]);
        }
        let c = self.polynomial.coeffs();
        let mut remaining = MAX_LIMBS - 1;
        let mut out = Vec::with_capacity(d + 1);
        out.push(Int::ONE);
        // At index i the required coefficient is c_{d-i} q^i / c_d.
        // Keep q^i / c_d in lowest terms throughout.
        let mut den = c[d].abs();
        let mut num = if c[d].is_negative() {
            Int::MINUS_ONE
        } else {
            Int::ONE
        };
        for x in c[..d].iter().rev() {
            if den.is_one() {
                num = LIMIT.mul(&num, q)?;
            } else {
                let g = den.gcd(q);
                if g.is_one() {
                    // This divisor cannot disappear by index d.
                    return Err(Error::Domain);
                }
                den = den.div_exact(&g);
                num = LIMIT.mul(&num, &q.div_exact(&g))?;
            }
            let a = if den.is_one() {
                x.mul(&num)
            } else {
                quotient(x, &den)?.mul(&num)
            };
            charge(&mut remaining, &a)?;
            out.push(a);
        }
        Self::new(out)
    }

    /// Tensor with a scaled dual, with parameters scale·αᵢ/βⱼ. Only
    /// the resulting polynomial must be integral. This can succeed
    /// even when the scaled dual of `rhs` has fractional coefficients.
    /// A zero scale drops all parameters.
    pub fn scaled_tensor_dual(&self, rhs: &Self, scale: &Int) -> Result<Self> {
        self.tensor_dual_ratio(rhs, &Rational::from(scale.clone()))
    }

    pub(super) fn tensor_dual_ratio(&self, rhs: &Self, scale: &Rational) -> Result<Self> {
        if self.degree() == 0 || rhs.degree() == 0 || scale.is_zero() {
            return Self::new(vec![Int::ONE]);
        }
        if self.degree() * rhs.degree() > MAX_DEGREE {
            return Err(Error::ResourceLimit);
        }
        if scale.is_integer() {
            match rhs.scaled_dual(scale.numerator()) {
                Ok(dual) => return self.tensor(&dual),
                Err(Error::Domain) => {}
                Err(e) => return Err(e),
            }
        }
        // The parameters of the complementary power are det(B)/βⱼ.
        // Delay division until after tensoring, when common factors
        // across the two inputs can cancel.
        let ratio = LIMIT.mul_rational(scale, &Rational::new(Int::ONE, rhs.determinant()))?;
        if rhs.degree() == 1 {
            return self.scale_parameters_rational(&ratio);
        }
        self.tensor(&rhs.exterior_power(rhs.degree() - 1)?)?
            .scale_parameters_rational(&ratio)
    }

    /// The trace-zero adjoint with parameters q αᵢ/αⱼ after removing
    /// one copy of q. Requires positive degree. The output must be
    /// integral, even when the scaled dual on its own is nonintegral.
    pub fn scaled_adjoint(&self, q: &Int) -> Result<Self> {
        let d = self.degree();
        if d == 0 {
            return Err(Error::Domain);
        }
        if q.is_zero() || d == 1 {
            return Self::new(vec![Int::ONE]);
        }
        let n = d * d - 1;
        if n > MAX_DEGREE {
            return Err(Error::ResourceLimit);
        }
        // Paired ratios have product q². Compute the first half by
        // Newton's identities and reflect it to obtain the second.
        let m = n / 2;
        let mut sums = self.power_sums(m)?;
        let (dual, correction) = match self.scaled_dual(q) {
            Ok(x) => (x, None),
            Err(Error::Domain) => {
                // The exterior power has parameters det/α. Apply q/det
                // only after multiplying the traces, so cancellation
                // across both factors is allowed.
                (
                    self.exterior_power(d - 1)?,
                    Some(Rational::new(q.clone(), self.determinant())),
                )
            }
            Err(e) => return Err(e),
        };
        let other = dual.power_sums(m)?;
        let mut scale = Rational::ONE;
        let mut power = Int::ONE;
        let mut remaining = MAX_LIMBS;
        for (a, b) in sums[1..].iter_mut().zip(&other[1..]) {
            *a = a.mul(b);
            if let Some(r) = &correction {
                scale = LIMIT.mul_rational(&scale, r)?;
                *a = quotient(a, scale.denominator())?.mul(scale.numerator());
            }
            power = LIMIT.mul(&power, q)?;
            *a -= &power;
            charge(&mut remaining, a)?;
        }
        let mut c = newton(&sums, m, 1, false)?;
        let step = LIMIT.mul(q, q)?;
        let mut factor = if n % 2 == 1 { -q } else { step.clone() };
        remaining = MAX_LIMBS;
        for x in &c {
            charge(&mut remaining, x)?;
        }
        for i in m + 1..=n {
            let a = c[n - i].mul(&factor);
            charge(&mut remaining, &a)?;
            c.push(a);
            if i < n {
                factor = LIMIT.mul(&factor, &step)?;
            }
        }
        Self::new(c)
    }
}
