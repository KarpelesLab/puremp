//! Primitive elements in the exact tensor product of two number fields.

use super::{Int, Matrix, NumberField, NumberFieldEmbedding, Poly, Rational};
use crate::{Error, Result};
use alloc::{vec, vec::Vec};

// Multiply by α+cβ in the tensor basis α^i β^j. The degrees are m and n.
// Only the last row and column require reduction modulo a defining polynomial.
fn advance(a: &NumberField, b: &NumberField, c: &Rational, power: &[Rational]) -> Vec<Rational> {
    let (m, n) = (a.degree(), b.degree());
    let mut next = vec![Rational::ZERO; power.len()];
    for (k, x) in power.iter().enumerate() {
        if x.is_zero() {
            continue;
        }
        let (i, j) = (k / n, k % n);
        if i + 1 < m {
            next[k + n] = next[k + n].add(x);
        } else {
            for (l, coef) in a.defining_polynomial().coeffs()[..m].iter().enumerate() {
                next[l * n + j].submul(coef, x);
            }
        }
        if j + 1 < n {
            next[k + 1].addmul(c, x);
        } else {
            let y = c.mul(x);
            for (l, coef) in b.defining_polynomial().coeffs()[..n].iter().enumerate() {
                next[i * n + l].submul(coef, &y);
            }
        }
    }
    next
}

impl NumberField {
    /// Returns all composita of this field and `other` as pairs of exact
    /// embeddings into a common target. There is one pair for each simple
    /// factor of the tensor product over ℚ. Isomorphic targets with
    /// different generator identifications can occur. No particular
    /// complex embedding of either field is assumed.
    ///
    /// For degrees `m` and `n`, try `α + cβ` for `c = 1, ..., max_shifts`
    /// until its powers form a full rational basis of the `m n` dimensional
    /// tensor product. Express both generators in that basis and factor the
    /// defining relation over ℚ. Each irreducible factor gives one target.
    /// Each attempt uses a dense rational matrix of order `m n`.
    ///
    /// Returns [`Error::NoConvergence`] if the shift budget is exhausted or
    /// a proposed embedding fails validation, and [`Error::ResourceLimit`]
    /// if matrix dimensions exceed the addressable range.
    ///
    /// ```
    /// use puremp::{NumberField, Poly, Rational};
    /// let field = |a: i64| NumberField::new(Poly::new([a, 0, 1].map(Rational::from).to_vec())).unwrap();
    /// let pairs = field(-2).composita(&field(-3), 2)?;
    /// assert_eq!(pairs.len(), 1);
    /// let (left,right) = &pairs[0];
    /// assert_eq!(left.target().degree(), 4);
    /// assert_eq!(left.generator_image().add(right.generator_image()), left.target().generator());
    /// # Ok::<(),puremp::Error>(())
    /// ```
    pub fn composita(
        &self,
        other: &Self,
        max_shifts: usize,
    ) -> Result<Vec<(NumberFieldEmbedding, NumberFieldEmbedding)>> {
        let n = other.degree();
        let dim = self.degree().checked_mul(n).ok_or(Error::ResourceLimit)?;
        let size = dim.checked_mul(dim).ok_or(Error::ResourceLimit)?;
        if size > isize::MAX as usize / core::mem::size_of::<Rational>() {
            return Err(Error::ResourceLimit);
        }
        for shift in 1..=max_shifts {
            let c = Rational::from_integer(Int::from(shift));
            let mut power = vec![Rational::ZERO; dim];
            power[0] = Rational::ONE;
            let mut basis = Matrix::filled(Rational::ZERO, dim, dim);
            for j in 0..dim {
                for (i, x) in power.iter().enumerate() {
                    basis.set(i, j, x.clone());
                }
                power = advance(self, other, &c, &power);
            }
            let Some(inverse) = basis.inverse() else {
                continue;
            };
            let coordinates =
                |v: Vec<Rational>| inverse.mul(&Matrix::new(dim, 1, v)).as_slice().to_vec();
            let mut relation: Vec<_> = coordinates(power).iter().map(Rational::neg).collect();
            relation.push(Rational::ONE);
            let image = |f: &Self, stride: usize| {
                let mut v = vec![Rational::ZERO; dim];
                for (i, x) in f.generator().poly().coeffs().iter().enumerate() {
                    v[i * stride] = x.clone();
                }
                Poly::new(coordinates(v))
            };
            let left = image(self, n);
            let right = image(other, 1);
            let mut pairs = Vec::new();
            let mut total = 0;
            for (factor, multiplicity) in Poly::new(relation).factor() {
                if multiplicity != 1 {
                    return Err(Error::NoConvergence);
                }
                let field = Self::new(factor).ok_or(Error::NoConvergence)?;
                total += field.degree();
                pairs.push((
                    self.embedding(&field.element(left.clone()))
                        .ok_or(Error::NoConvergence)?,
                    other
                        .embedding(&field.element(right.clone()))
                        .ok_or(Error::NoConvergence)?,
                ));
            }
            if total != dim {
                return Err(Error::NoConvergence);
            }
            return Ok(pairs);
        }
        Err(Error::NoConvergence)
    }
}
