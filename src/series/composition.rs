//! Low products, substitution and compositional inversion.

use super::{Taylor, finite_coefficients, multiple};
use crate::{Error, Field, Result, Ring};
use alloc::{vec, vec::Vec};

fn trim<T: Ring>(xs: &[T], count: usize) -> &[T] {
    let xs = &xs[..xs.len().min(count)];
    let len = xs.iter().rposition(|x| !x.is_zero()).map_or(0, |i| i + 1);
    &xs[..len]
}

fn accumulate<T: Ring>(out: &mut T, term: T, zero: &T) {
    if T::EXACT && out.is_zero() {
        *out = term;
    } else {
        *out = core::mem::replace(out, zero.clone()) + term;
    }
}

// Keep the first count coefficients, including any trailing zeros. The
// sample controls the precision of the initial zeros for rounded rings.
pub(super) fn product<T: Ring>(a: &[T], b: &[T], count: usize, zero: &T) -> Vec<T> {
    let mut out = vec![zero.clone(); count];
    let Some(i) = a.iter().take(count).position(|c| !c.is_zero()) else {
        return out;
    };
    let Some(j) = b.iter().take(count - i).position(|c| !c.is_zero()) else {
        return out;
    };
    let dst = &mut out[i + j..];
    let a = trim(&a[i..], dst.len());
    let b = trim(&b[j..], dst.len());

    // Packing a sparse polynomial or a very short product is expensive.
    // The hook receives slices whose leading coefficients are nonzero.
    let dense = |xs: &[T]| xs.iter().filter(|x| !x.is_zero()).count() >= xs.len().div_ceil(2);
    if T::EXACT
        && a.len().min(b.len()) >= 32
        && dense(a)
        && dense(b)
        && let Some(full) = T::poly_mul(a, b)
    {
        for (d, c) in dst.iter_mut().zip(full) {
            *d = c;
        }
        return out;
    }
    // Keep the same order of products, including for rounded fields,
    // while avoiding repeated scans through a long sparse right operand.
    if a.len() >= 8 && b.len() >= 8 && b.iter().filter(|x| !x.is_zero()).count() <= b.len() / 4 {
        let active: Vec<_> = b.iter().enumerate().filter(|(_, x)| !x.is_zero()).collect();
        for (k, x) in a.iter().enumerate() {
            if !x.is_zero() {
                for &(j, y) in &active {
                    if k + j >= dst.len() {
                        break;
                    }
                    accumulate(&mut dst[k + j], x.clone() * y.clone(), zero);
                }
            }
        }
        return out;
    }
    for (k, x) in a.iter().enumerate() {
        if !x.is_zero() {
            for (d, y) in dst[k..].iter_mut().zip(b) {
                if !y.is_zero() {
                    accumulate(d, x.clone() * y.clone(), zero);
                }
            }
        }
    }
    out
}

impl<T: Ring> Taylor<T> {
    /// Substitutes `inner(t)` for the offset. Returns [`Error::Domain`] if
    /// orders differ or the inner constant is nonzero. A nonzero shift
    /// would require coefficients beyond the known truncation order.
    ///
    /// Dense exact series use blocks of consecutive powers. For rounded
    /// coefficients the products and additions retain Horner order.
    pub fn compose(&self, inner: &Self) -> Result<Self> {
        if self.order() != inner.order() || !inner.value().is_zero() {
            return Err(Error::Domain);
        }
        Ok(Self::new(compose(
            self.coefficients(),
            inner.coefficients(),
            self.order(),
        )))
    }
}

// An inner series of valuation v raises the lowest degree by v at each
// multiplication. At outer offset k we only need terms through n - k*v.
fn compose<T: Ring>(outer: &[T], inner: &[T], n: usize) -> Vec<T> {
    let zero = outer[0].zero();
    let constant = || {
        // The final Horner multiplication starts with the linear
        // coefficient as its constant, even when the inner series is zero.
        let mut out = vec![outer.get(1).unwrap_or(&outer[0]).zero(); n + 1];
        out[0] = outer[0].clone();
        out
    };
    let inner = trim(inner, n + 1);
    let Some(v) = inner.iter().position(|c| !c.is_zero()) else {
        return constant();
    };
    let outer = trim(outer, n / v + 1);
    if outer.len() <= 1 {
        return constant();
    }
    if T::EXACT && inner.len() == v + 1 {
        // Substituting c*t^v is a scatter with successive scalar powers.
        let mut out = constant();
        let c = &inner[v];
        if *c == c.one() {
            for (i, a) in outer.iter().enumerate().skip(1) {
                out[i * v] = a.clone();
            }
        } else {
            let mut power = c.clone();
            for (i, a) in outer.iter().enumerate().skip(1) {
                if i > 1 {
                    power = power * c.clone();
                }
                out[i * v] = a.clone() * power.clone();
            }
        }
        return out;
    }

    // Brent–Kung rectangular splitting. Store u^1,...,u^m once, evaluate
    // each block as a linear combination, then use Horner in u^m. This
    // takes about 2 sqrt(n) series products for a dense order-n input.
    let block = if T::EXACT && outer.len() >= 16 {
        let m = outer.len().isqrt();
        // Powers of a low-degree polynomial are short. A wider block
        // reduces the number of full-length Horner multiplications.
        if inner.len() - v < 8 { 2 * m } else { m }
    } else {
        1
    };
    let mut powers = Vec::new();
    if block > 1 {
        powers.push(inner.to_vec());
        for i in 1..block {
            let prev = &powers[i - 1];
            let count = (n + 1).min(prev.len().saturating_add(inner.len() - 1));
            let next = product(prev, inner, count, &zero);
            powers.push(next);
        }
    }
    let step = powers.last().map_or(inner, Vec::as_slice);
    let mut out = Vec::new();
    for (k, coeffs) in outer.chunks(block).enumerate().rev() {
        let count = n + 1 - k * block * v;
        out = if out.is_empty() {
            vec![zero.clone(); count]
        } else {
            product(&out, step, count, &out[0].zero())
        };
        out[0] = coeffs[0].clone();
        for (a, power) in coeffs[1..].iter().zip(&powers) {
            if !a.is_zero() {
                for (d, b) in out.iter_mut().zip(power) {
                    if !b.is_zero() {
                        accumulate(d, a.clone() * b.clone(), &zero);
                    }
                }
            }
        }
    }
    out
}

impl<T: Field> Taylor<T> {
    /// Compositional inverse through the stored order. For an exact field,
    /// `f.compose(&g)` and `g.compose(&f)` both give `t` modulo `t^(n+1)`.
    ///
    /// Returns [`Error::Domain`] for a nonzero constant, an unknown linear
    /// term (order zero), a linear term without an inverse, or nonfinite
    /// input coefficients. Newton iteration works in every characteristic.
    /// Low-degree exact binomials can use a coefficient formula when
    /// its integer divisors are invertible. Rounded coefficients inherit
    /// the element precision and may lose accuracy through cancellation.
    ///
    /// ```
    /// use puremp::{Rational, Taylor};
    /// let t = Taylor::variable(Rational::ZERO, 5);
    /// let f = &t - &t.pow(2);
    /// let g = f.revert()?;
    /// assert_eq!(g.coefficients(), [0, 1, 1, 2, 5, 14].map(Rational::from));
    /// assert_eq!(f.compose(&g)?, t);
    /// # Ok::<(), puremp::Error>(())
    /// ```
    pub fn revert(&self) -> Result<Self> {
        if self.order() == 0 || !self.value().is_zero() || !finite_coefficients(&self.coefficients)
        {
            return Err(Error::Domain);
        }
        let inverse = self.coefficients[1].inv().ok_or(Error::Domain)?;
        let zero = self.value().zero();
        if T::EXACT
            && T::CHEAP_INV
            && self.order() >= 32
            && let Some(g) = revert_binomial(&self.coefficients, &inverse)
        {
            return Ok(Self::new(g));
        }
        let mut g = vec![zero.clone(), inverse];
        // No correction is needed below the first nonlinear term.
        let known = self.coefficients[2..]
            .iter()
            .position(|x| !x.is_zero())
            .map_or(self.coefficients.len(), |i| i + 2);
        g.resize(known, zero.clone());
        // If f(g) = t + O(t^(d+1)), then f'(g)*g' = 1 + O(t^d).
        // Thus the Newton correction through degree 2d is simply
        // -(f(g)-t)*g'. Only the new high coefficients are required.
        while g.len() <= self.order() {
            let d = g.len() - 1;
            let limit = d.saturating_mul(2);
            // Plan exact precisions backwards from the requested order.
            // For order 192, computing through 96 suffices before the
            // last step. Keep the original rounding sequence for floats.
            let mut next = limit.min(self.order());
            if T::EXACT {
                next = self.order();
                while next > limit {
                    next = next.div_ceil(2);
                }
            }
            let residual = compose(&self.coefficients, &g, next);
            let slope: Vec<_> = (1..=next - d).map(|i| multiple(&g[i], i)).collect();
            let correction = product(&residual[d + 1..], &slope, next - d, &zero);
            g.extend(correction.into_iter().map(|c| -c));
        }
        Ok(Self::new(g))
    }
}

// For f(t) = a t + b t^m, Lagrange inversion gives
// g_{1+(m-1)k} = a⁻¹ (-b/a^m)^k binom(mk,k) / (1+(m-1)k).
// Other coefficients vanish. Use successive ratios for low degrees,
// falling back to Newton if any required integer is a nonunit.
fn revert_binomial<T: Field>(f: &[T], inverse: &T) -> Option<Vec<T>> {
    let mut terms = f.iter().enumerate().skip(2).filter(|(_, x)| !x.is_zero());
    let (m, b) = terms.next()?;
    if m > 8 || terms.next().is_some() {
        return None;
    }
    let r = m - 1;
    let one = inverse.one();
    let mut ratio = -b.clone();
    if *inverse != one {
        for _ in 0..m {
            ratio = ratio * inverse.clone();
        }
    }
    let mut g = vec![inverse.zero(); f.len()];
    g[1] = inverse.clone();
    g[m] = ratio.clone() * inverse.clone();
    let factor = multiple(&ratio, m);
    for k in 2..=(f.len() - 2) / r {
        // Cancel mk/k = m and common factors of the remaining two
        // products. The numerator ends at mk-1, the denominator starts
        // at r(k-1)+2, and at most min(r,k-2) factors survive on each side.
        let mut numerator = factor.clone();
        let mut denominator = one.clone();
        for i in 0..r.min(k - 2) {
            numerator = multiple(&numerator, m * k - 1 - i);
            denominator = multiple(&denominator, r * (k - 1) + 2 + i);
        }
        let scale = numerator * denominator.inv()?;
        g[1 + r * k] = g[1 + r * (k - 1)].clone() * scale;
    }
    Some(g)
}
