//! Arithmetic with a finite window of known Laurent coefficients.

use super::{MAX_LIMBS, QExpansion, charge, charge_rational, check_range, product};
use crate::{Error, Int, Rational, Result};
use alloc::vec::Vec;

impl QExpansion {
    pub(super) fn tabulate(
        first: i32,
        through: i32,
        mut f: impl FnMut(i32) -> Rational,
    ) -> Result<Self> {
        check_range(first, through)?;
        let mut remaining = MAX_LIMBS;
        let mut coefficients = Vec::with_capacity((through - first + 1) as usize);
        for j in first..=through {
            let c = f(j);
            charge_rational(&mut remaining, &c)?;
            coefficients.push(c);
        }
        Ok(Self {
            first,
            coefficients,
        })
    }

    fn combine(&self, rhs: &Self, subtract: bool) -> Result<Self> {
        let first = self.first.min(rhs.first);
        let through = self.through().min(rhs.through());
        Self::tabulate(first, through, |n| {
            let x = self.coefficient(n).unwrap_or(&Rational::ZERO);
            let y = rhs.coefficient(n).unwrap_or(&Rational::ZERO);
            if subtract { x.sub(y) } else { x.add(y) }
        })
    }

    /// Sum through the smaller of the two known upper bounds.
    pub fn add(&self, rhs: &Self) -> Result<Self> {
        self.combine(rhs, false)
    }

    /// Difference through the smaller of the two known upper bounds.
    pub fn sub(&self, rhs: &Self) -> Result<Self> {
        self.combine(rhs, true)
    }

    /// Multiply every coefficient by a rational number.
    pub fn scale(&self, scalar: &Rational) -> Result<Self> {
        Self::tabulate(self.first, self.through(), |n| {
            self.coefficients[(n - self.first) as usize].mul(scalar)
        })
    }

    /// Logarithmic q derivative θ = q d/dq, multiplying each term by
    /// its signed exponent. The exponent range is preserved.
    pub fn theta(&self) -> Result<Self> {
        Self::tabulate(self.first, self.through(), |n| {
            let c = &self.coefficients[(n - self.first) as usize];
            Rational::new(c.numerator().mul(&Int::from(n)), c.denominator().clone())
        })
    }

    // Lower bound on the order of vanishing, including an all-zero prefix.
    fn valuation(&self) -> i32 {
        let count = self.coefficients.iter().take_while(|x| x.is_zero()).count();
        self.first + count as i32
    }

    /// Cauchy product through every exponent determined by the inputs.
    /// A pole can decrease the known upper bound, and zeros can increase it.
    /// Returns [`Error::ResourceLimit`] if the resulting range or the
    /// integer convolution exceeds the bounds on [`QExpansion`].
    pub fn mul(&self, rhs: &Self) -> Result<Self> {
        let first = self.first + rhs.first;
        let through = (self.through() + rhs.valuation()).min(rhs.through() + self.valuation());
        check_range(first, through)?;
        let len = (through - first + 1) as usize;
        let (a, da) = clear_denominators(&self.coefficients[..len.min(self.coefficients.len())])?;
        let (b, db) = clear_denominators(&rhs.coefficients[..len.min(rhs.coefficients.len())])?;
        let numerator = product(a, b, len)?;
        let den = da.mul(&db);
        Self::tabulate(first, through, |n| {
            Rational::new(numerator[(n - first) as usize].clone(), den.clone())
        })
    }
}

// One common denominator per input lets the convolution use integer
// polynomial multiplication. Reject excessive LCM growth before scaling.
fn clear_denominators(xs: &[Rational]) -> Result<(Vec<Int>, Int)> {
    let mut den = Int::ONE;
    for x in xs {
        if x.denominator().is_one() || x.denominator() == &den {
            continue;
        }
        if x.denominator().limbs().len() > 4096 {
            return Err(Error::ResourceLimit);
        }
        den = den.lcm(x.denominator());
        if den.limbs().len() > 4096 {
            return Err(Error::ResourceLimit);
        }
    }
    let mut scaled = Vec::with_capacity(xs.len());
    let mut remaining = MAX_LIMBS;
    for x in xs {
        let value = if x.denominator() == &den {
            x.numerator().clone()
        } else {
            x.numerator().mul(&den.div_exact(x.denominator()))
        };
        charge(&mut remaining, &value)?;
        scaled.push(value);
    }
    Ok((scaled, den))
}
