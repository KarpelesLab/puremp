//! Real rational powers from the logarithmic derivative.

use super::{Taylor, TaylorCoefficient, finite_coefficients};
use crate::{Error, Int, Rational, Result, Ring};
use alloc::vec::Vec;

pub(super) fn rational_constant(x: &Rational, p: i32, q: u32) -> Result<Rational> {
    // A nonunit q-th power needs at least q + 1 bits. Check before
    // starting the integer root algorithm for an enormous degree.
    let root = |a: &Int| {
        if q == 0 || (a.bit_len() > 1 && q >= a.bit_len()) {
            return Err(Error::Domain);
        }
        a.nth_root_exact(q).ok_or(Error::Domain)
    };
    let r = Rational::new(root(x.numerator())?, root(x.denominator())?);
    if (-1..=1).contains(&p) {
        r.checked_pow(p)
    } else {
        // A compact exponent must not expand a small center into gigabytes.
        crate::Limits::new(0, 1 << 24, 0).pow_rational(&r, p)
    }
}

#[cfg(feature = "float")]
pub(super) fn float_constant(x: &crate::Float, p: i32, q: u32) -> Result<crate::Float> {
    use crate::RoundingMode::Nearest;
    if p == 1 {
        x.checked_rootn(q, x.precision(), Nearest)
    } else {
        x.checked_pow_ratio(i64::from(p), q, x.precision(), Nearest)
    }
}

impl<T: TaylorCoefficient> Taylor<T> {
    /// Real `n`th root. The center must be nonzero for `n > 1` and
    /// positive for even `n`. Returns [`Error::Domain`] for `n = 0`,
    /// singular centers and roots outside the coefficient field.
    pub fn rootn(&self, n: u32) -> Result<Self> {
        self.pow_ratio(1, n)
    }

    /// Real cube root at a nonzero center, including negative centers.
    pub fn cbrt(&self) -> Result<Self> {
        self.rootn(3)
    }

    /// Real power with exponent `p/q`, reduced before checking the domain.
    /// Odd denominators permit negative centers. Over the rationals,
    /// both parts of the center must admit exact roots of the reduced degree.
    ///
    /// Returns [`Error::Domain`] for `q = 0`, nonfinite inputs, nonintegral
    /// powers at zero or an unrepresentable real branch. Negative integral
    /// powers at zero give [`Error::DivisionByZero`]. As with [`Self::pow`],
    /// the zeroth power is one, including at zero.
    ///
    /// Rational constant powers with reduced numerator of magnitude above
    /// one are limited to 2²⁴ bits per component. Floating-point constants
    /// respect the checked scalar root and power budgets. Exceeding these
    /// limits gives [`Error::ResourceLimit`]. A floating-point coefficient
    /// outside the exponent range gives [`Error::Overflow`].
    pub fn pow_ratio(&self, p: i32, q: u32) -> Result<Self> {
        if q == 0 || !finite_coefficients(self.coefficients()) {
            return Err(Error::Domain);
        }
        if p == 0 {
            return Ok(self.one());
        }
        let (mut a, mut b) = (p.unsigned_abs(), q);
        while b != 0 {
            (a, b) = (b, a % b);
        }
        // The gcd can be 2^31 when p is i32::MIN.
        let p = (i64::from(p) / i64::from(a)) as i32;
        let q = q / a;
        if (p, q) == (1, 1) {
            return Ok(self.clone());
        }
        if self.value().is_zero() {
            if q != 1 {
                return Err(Error::Domain);
            }
            if p < 0 {
                return Err(Error::DivisionByZero);
            }
            if (p as usize) > self.order() {
                return Ok(self.zero());
            }
            return self.power_at_zero(p as usize);
        }
        if (p, q) == (1, 2) {
            return self.sqrt();
        }
        let constant = self.value().pow_ratio_constant(p, q)?;
        let mut out = Self::constant(constant, self.order());
        self.power_recurrence(&mut out, p, q)?;
        Ok(out)
    }

    // q x y' = p x' y gives
    // q n x₀ yₙ = sum_{k=1}^n ((p+q)k - q n) xₖ y_{n-k}.
    // Form the weights exactly before conversion. In particular, a small
    // nonzero weight must survive cancellation at low working precision.
    pub(super) fn power_recurrence(&self, out: &mut Self, p: i32, q: u32) -> Result<()> {
        let q = i128::from(q);
        let slope = i128::from(p) + q;
        let terms: Vec<_> = self
            .coefficients
            .iter()
            .enumerate()
            .skip(1)
            .filter(|(_, x)| !x.is_zero())
            .map(|(k, x)| (k, x, slope * k as i128))
            .collect();
        if terms.is_empty() {
            return Ok(());
        }
        let x0 = self.value();
        for n in 1..=self.order() {
            let qn = q * n as i128;
            let products =
                terms
                    .iter()
                    .take_while(|(k, _, _)| *k <= n)
                    .filter_map(|&(k, x, weight)| {
                        let y = &out.coefficients[n - k];
                        (weight != qn && !y.is_zero()).then_some((weight - qn, x, y))
                    });
            let value = x0.power_coefficient(x0.zero(), products, qn)?;
            if !value.is_zero() {
                out.coefficients[n] = value;
            }
        }
        Ok(())
    }

    // At zero, use the same multiplication order as pow. For rounded
    // coefficients keep the products checked, discarding powers of t
    // beyond the truncation before any potentially overflowing square.
    fn power_at_zero(&self, mut n: usize) -> Result<Self> {
        if T::EXACT {
            return Ok(self.pow(n as u64));
        }
        let mut out = self.zero();
        let Some(v) = self.coefficients.iter().position(|x| !x.is_zero()) else {
            return Ok(out);
        };
        if v > self.order() / n {
            return Ok(out);
        }
        let start = n * v;
        let count = self.coefficients.len() - start;
        let unit = self.value().one();
        let multiply = |a: &[T], b: &[T]| -> Result<Vec<T>> {
            let active: Vec<_> = a.iter().enumerate().filter(|(_, x)| !x.is_zero()).collect();
            (0..count)
                .map(|j| {
                    let terms = active
                        .iter()
                        .take_while(|(i, _)| *i <= j)
                        .filter_map(|&(i, x)| {
                            let y = &b[j - i];
                            (!y.is_zero()).then_some((1, x, y))
                        });
                    unit.power_coefficient(unit.zero(), terms, 1)
                })
                .collect()
        };
        let mut x = self.coefficients[v..v + count].to_vec();
        let mut y = Self::constant(unit.clone(), count - 1).coefficients;
        while n > 0 {
            if n & 1 != 0 {
                y = multiply(&y, &x)?;
            }
            n >>= 1;
            if n > 0 {
                x = multiply(&x, &x)?;
            }
        }
        out.coefficients[start..].clone_from_slice(&y);
        Ok(out)
    }
}

#[cfg(feature = "float")]
pub(super) fn float_coefficient<'a>(
    denominator: &crate::Float,
    start: crate::Float,
    terms: impl Iterator<Item = (i128, &'a crate::Float, &'a crate::Float)>,
    scale: i128,
) -> Result<crate::Float> {
    use crate::RoundingMode::Nearest;
    // Carry the binary scale separately so each rounded multiplication
    // and division can use the original precision even at i64 endpoints.
    let (mut sum, mut e) = start.frexp();
    for (weight, x, y) in terms {
        let (a, i) = x.frexp();
        let (b, j) = y.frexp();
        let a = match weight {
            -1 => -a,
            1 => a,
            _ => denominator.integer_constant(weight) * a,
        };
        let (mut term, k) = (a * b).frexp();
        let mut f = i + j + k;
        if sum.is_zero() {
            e = f;
        }
        if term.is_zero() {
            f = e;
        }
        // Both nonzero fractions have magnitude in [1/2, 1). Beyond
        // p+2 bits the smaller cannot affect nearest rounding, even at
        // a power of two. Avoid converting the full scale gap to i64.
        let p = sum.precision().max(term.precision());
        let top = e.max(f);
        let least = -i128::from(p) - 2;
        sum.checked_ldexp_assign((e - top).max(least))?;
        term.checked_ldexp_assign((f - top).max(least))?;
        let (s, shift) = sum.checked_add(&term, p, Nearest)?.frexp();
        sum = s;
        e = top + shift;
    }
    let (d, shift) = denominator.frexp();
    let d = denominator.integer_constant(scale) * d;
    let p = sum.precision().max(d.precision());
    let mut out = sum.checked_div(&d, p, Nearest)?;
    out.checked_ldexp_assign(e - shift)?;
    Ok(out)
}
