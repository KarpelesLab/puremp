//! Certified real embeddings of the simultaneous level-one eigenforms.
use super::HeckeEigenforms;
use crate::{
    Error, Float, Int, Poly, Result, RoundingMode, SturmSequence, special::bounds::Bounds,
};
use RoundingMode::{TowardNegative as Down, TowardPositive as Up};
use alloc::{borrow::Cow, vec::Vec};

const MAX_PRECISION: u64 = 4096;
const GUARDS: [u64; 4] = [96, 256, 1024, 4096];

/// A reusable plan for evaluating normalized Hecke eigenforms in increasing
/// order of their T₂ eigenvalues. All indices are zero-based.
#[doc = include_str!("../../../../../../docs/hecke_embeddings.md")]
#[derive(Clone)]
pub struct HeckeEmbeddings {
    forms: HeckeEigenforms,
    sequence: SturmSequence,
    shift: u64,
    precision: u64,
    roots: Vec<Root>,
}

impl core::fmt::Debug for HeckeEmbeddings {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("HeckeEmbeddings")
            .field("weight", &self.weight())
            .field("dimension", &self.dimension())
            .field("through", &self.through())
            .field("precision", &self.precision())
            .finish_non_exhaustive()
    }
}

#[derive(Clone)]
struct Root {
    value: Bounds,
    reciprocal: Bounds,
}

impl HeckeEigenforms {
    /// Certify all real embeddings at a common precision of 1 through 4096
    /// bits. The plan owns its exact coefficient table. The Sturm chain
    /// size test is described on [`HeckeEmbeddings`].
    pub fn real_embeddings(&self, precision: u64) -> Result<HeckeEmbeddings> {
        if precision == 0 {
            return Err(Error::Domain);
        }
        if precision > MAX_PRECISION {
            return Err(Error::ResourceLimit);
        }
        // Substitute X = 2^s Y. Deligne gives |Y| < 1 and the leading
        // coefficient is now on the scale of the largest coefficients.
        // This avoids a long initial bisection from the Cauchy bound.
        let shift = u64::from(self.weight / 2 + 1);
        let d = self.dimension();
        let coefficients = self.polynomial.coeffs();
        let height = coefficients
            .iter()
            .enumerate()
            .map(|(j, c)| u64::from(c.bit_len()) + j as u64 * shift)
            .max()
            .unwrap();
        // Same subresultant storage estimate as the checked rational
        // constructor. The input is integral and d ≤ 42 already.
        if height > 16_384 || (d as u64).pow(3) * (height + 16) > 1 << 27 {
            return Err(Error::ResourceLimit);
        }
        let scaled = Poly::new(
            coefficients
                .iter()
                .enumerate()
                .map(|(j, c)| c.mul_2k(j as u64 * shift))
                .collect(),
        );
        let sequence = SturmSequence::from_integer(&scaled);
        if sequence.real_root_count() != d {
            return Err(Error::Domain);
        }
        for extra in GUARDS {
            let w = precision + extra;
            let mut roots = Vec::with_capacity(d);
            for (index, lo) in sequence.real_roots(w, Down).into_iter().enumerate() {
                // A downward rounding and its successor always enclose
                // the root. Obtain both endpoints directly for a linear
                // polynomial or zero, preserving exact point values.
                let hi = if d == 1 || lo.is_zero() {
                    sequence.real_root(index, w, Up).ok_or(Error::Domain)?
                } else {
                    lo.next_up()
                };
                let Some(root) = Root::new(lo, hi, shift, self.denominator())? else {
                    break;
                };
                roots.push(root);
            }
            if roots.len() == d {
                return Ok(HeckeEmbeddings {
                    forms: self.clone(),
                    sequence,
                    shift,
                    precision,
                    roots,
                });
            }
        }
        Err(Error::ResourceLimit)
    }
}

// Distinguish exact rational values before interval evaluation. When
// N = c χ′, the eigenvalue c is an algebraic integer, hence an integer.
// This includes every one-dimensional space and the coefficients at
// n=0 and n=1. Direct integer rounding resolves midpoint ties exactly.
enum Coefficient<'a> {
    Integer(Int),
    Generator,
    Polynomial(Cow<'a, Poly<Int>>),
}

impl HeckeEmbeddings {
    /// Weight of every embedded form.
    pub fn weight(&self) -> u32 {
        self.forms.weight()
    }

    /// Number of distinct embeddings.
    pub fn dimension(&self) -> usize {
        self.roots.len()
    }

    /// Last index in the stored Fourier table.
    pub fn through(&self) -> usize {
        self.forms.through()
    }

    /// Common output precision in bits.
    pub fn precision(&self) -> u64 {
        self.precision
    }

    /// Correctly rounded T₂ eigenvalue. Index zero selects the smallest
    /// exact eigenvalue, even when several round to the same value.
    pub fn checked_eigenvalue(&self, index: usize, mode: RoundingMode) -> Result<Float> {
        let root = self.roots.get(index).ok_or(Error::Domain)?;
        if let Some(x) = rounded(&root.value, self.precision, mode) {
            return Ok(x);
        }
        // Scaling by an exact power of two preserves the rounding grid.
        self.sequence
            .real_root(index, self.precision, mode)
            .ok_or(Error::Domain)?
            .checked_ldexp(self.shift)
    }

    /// Correctly rounded coefficient of qⁿ in the selected embedding.
    /// Accepts the same indices as [`HeckeEigenforms::coefficient_numerator`].
    /// Unresolved rounding boundaries give [`Error::ResourceLimit`].
    pub fn checked_coefficient(&self, index: usize, n: usize, mode: RoundingMode) -> Result<Float> {
        if index >= self.dimension() {
            return Err(Error::Domain);
        }
        self.evaluate(index, &self.coefficient(n)?, mode)
    }

    /// The coefficient of qⁿ in every embedding, ordered by increasing
    /// T₂ eigenvalue. Computes the exact numerator only once.
    pub fn checked_conjugates(&self, n: usize, mode: RoundingMode) -> Result<Vec<Float>> {
        let value = self.coefficient(n)?;
        (0..self.dimension())
            .map(|index| self.evaluate(index, &value, mode))
            .collect()
    }

    /// Tight outward enclosure at the plan precision. Both endpoints
    /// are certified directed roundings of the exact coefficient.
    #[cfg(feature = "interval")]
    pub fn coefficient_interval(&self, index: usize, n: usize) -> Result<crate::Interval> {
        if index >= self.dimension() {
            return Err(Error::Domain);
        }
        let value = self.coefficient(n)?;
        let (lo, hi) = match &value {
            Coefficient::Polynomial(num) => self.certify(index, num, |range| {
                Some((
                    rounded(range, self.precision, Down)?,
                    rounded(range, self.precision, Up)?,
                ))
            })?,
            _ => (
                self.evaluate(index, &value, Down)?,
                self.evaluate(index, &value, Up)?,
            ),
        };
        Ok(crate::Interval::new(lo, hi, self.precision))
    }

    fn coefficient(&self, n: usize) -> Result<Coefficient<'_>> {
        if n == 2 {
            return Ok(Coefficient::Generator);
        }
        let num = match self.forms.numerators.get(n) {
            Some(p) => Cow::Borrowed(p),
            None => Cow::Owned(self.forms.coefficient_numerator(n)?),
        };
        let Some(leading) = num.leading() else {
            return Ok(Coefficient::Integer(Int::ZERO));
        };
        let den = self.forms.denominator();
        if num.degree() == den.degree() {
            let (c, rem) = leading.div_rem_trunc(den.leading().unwrap());
            if rem.is_zero()
                && den
                    .coeffs()
                    .iter()
                    .zip(num.coeffs())
                    .all(|(a, b)| c.mul(a) == *b)
            {
                return Ok(Coefficient::Integer(c));
            }
        }
        Ok(Coefficient::Polynomial(num))
    }

    fn evaluate(&self, index: usize, value: &Coefficient<'_>, mode: RoundingMode) -> Result<Float> {
        match value {
            Coefficient::Integer(c) => Ok(Float::from_int(c, self.precision, mode)),
            Coefficient::Generator => self.checked_eigenvalue(index, mode),
            Coefficient::Polynomial(p) => {
                self.certify(index, p, |y| rounded(y, self.precision, mode))
            }
        }
    }

    fn certify<T>(
        &self,
        index: usize,
        num: &Poly<Int>,
        accept: impl Fn(&Bounds) -> Option<T>,
    ) -> Result<T> {
        let root = &self.roots[index];
        let attempt = |r: &Root| -> Result<Option<T>> {
            let y = horner(num, &r.value)?.mul(&r.reciprocal)?;
            Ok(accept(&y))
        };
        if let Some(x) = attempt(root)? {
            return Ok(x);
        }
        // Refine only this root, reusing the exact Sturm chain.
        for extra in GUARDS {
            let w = self.precision + extra;
            if w <= root.value.lo.precision() {
                continue;
            }
            let endpoint = |r| self.sequence.real_root(index, w, r).ok_or(Error::Domain);
            if let Some(r) = Root::new(
                endpoint(Down)?,
                endpoint(Up)?,
                self.shift,
                self.forms.denominator(),
            )? && let Some(x) = attempt(&r)?
            {
                return Ok(x);
            }
        }
        Err(Error::ResourceLimit)
    }
}

impl Root {
    fn new(lo: Float, hi: Float, shift: u64, den: &Poly<Int>) -> Result<Option<Self>> {
        let value = Bounds {
            lo: lo.checked_ldexp(shift)?,
            hi: hi.checked_ldexp(shift)?,
        };
        let derivative = horner(den, &value)?;
        let w = value.lo.precision();
        let one = Bounds::integer(1, w);
        let zero = Float::zero(w);
        let reciprocal = if derivative.lo > zero {
            one.div(&derivative)?
        } else if derivative.hi < zero {
            one.div(&derivative.neg())?.neg()
        } else {
            return Ok(None);
        };
        Ok(Some(Self { value, reciprocal }))
    }
}

fn horner(p: &Poly<Int>, x: &Bounds) -> Result<Bounds> {
    let w = x.lo.precision();
    let integer = |c: &Int| Bounds::at(|mode| Ok(Float::from_int(c, w, mode)));
    let Some((leading, rest)) = p.coeffs().split_last() else {
        return Ok(Bounds::integer(0, w));
    };
    let mut acc = integer(leading)?;
    for c in rest.iter().rev() {
        acc = acc.mul(x)?.add(&integer(c)?);
    }
    Ok(acc)
}

fn rounded(bounds: &Bounds, precision: u64, mode: RoundingMode) -> Option<Float> {
    let lo = bounds.lo.round(precision, mode);
    let hi = bounds.hi.round(precision, mode);
    (lo == hi && lo.is_sign_negative() == hi.is_sign_negative()).then_some(lo)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lfunctions::ModularFormBasis;

    #[test]
    fn refine_only_when_the_cached_interval_crosses_a_boundary() {
        let forms = ModularFormBasis::new(24, 3)
            .unwrap()
            .cusp_eigenforms()
            .unwrap();
        let plan = forms.real_embeddings(53).unwrap();
        // A synthetic query 2^m + a₃ is just above 2^m in the first
        // embedding and just below in the second. The sign of a₃
        // becomes invisible at the initial working precision.
        let shifted = |m| {
            let shift = forms.denominator().scalar_mul(&Int::ONE.mul_2k(m));
            Coefficient::Polynomial(Cow::Owned(shift.add(&forms.numerators[3])))
        };
        let x = Float::from_int(&Int::ONE.mul_2k(240), 53, Down);
        let p = shifted(240);
        assert_eq!(plan.evaluate(0, &p, Up).unwrap(), x.next_up());
        assert_eq!(plan.evaluate(1, &p, Up).unwrap(), x);
        assert_eq!(plan.evaluate(0, &p, Down).unwrap(), x);
        assert_eq!(plan.evaluate(1, &p, Down).unwrap(), x.next_down());
        assert_eq!(
            plan.evaluate(0, &shifted(8192), Up),
            Err(Error::ResourceLimit)
        );
    }
}
