//! Componentwise single rounding for finite complex arithmetic.
use super::{Accumulator, Product};
use crate::{Complex, Error, Float, Result, RoundingMode};

type C = Complex<Float>;

#[derive(Default)]
struct Components {
    re: Accumulator,
    im: Accumulator,
    product: Product,
}

impl Components {
    fn add(&mut self, z: &C) -> Result<()> {
        for (x, acc) in [(&z.re, &mut self.re), (&z.im, &mut self.im)] {
            if !x.is_finite() {
                return Err(Error::Domain);
            }
            self.product
                .accumulate_finite(acc, x, None, x.is_sign_negative());
        }
        Ok(())
    }

    // Conjugating the first operand flips the signs of both terms
    // involving its imaginary part. Retain the signs of zero products.
    fn multiply<const CONJ: bool, const SUB: bool>(&mut self, x: &C, y: &C) -> Result<()> {
        let (a, b, c, d) = (&x.re, &x.im, &y.re, &y.im);
        if ![a, b, c, d].into_iter().all(Float::is_finite) {
            return Err(Error::Domain);
        }
        let mut term = |acc: &mut Accumulator, u: &Float, v: &Float, sub| {
            let negative = u.is_sign_negative() ^ v.is_sign_negative() ^ sub ^ SUB;
            self.product.accumulate_finite(acc, u, Some(v), negative);
        };
        term(&mut self.re, a, c, false);
        term(&mut self.re, b, d, !CONJ);
        term(&mut self.im, a, d, false);
        term(&mut self.im, b, c, CONJ);
        Ok(())
    }

    fn finish(self, p: u64, mode: RoundingMode) -> Result<C> {
        Ok(C::new(
            self.re.finish(p, mode, false)?.0,
            self.im.finish(p, mode, false)?.0,
        ))
    }
}

impl Complex<Float> {
    /// Multiplies two finite complex numbers, rounding each component
    /// once. Both real products contributing to a component are exact.
    /// Nonfinite inputs give [`Error::Domain`]. Exponent overflow is
    /// checked only on the rounded result. As for [`Self::checked_div`],
    /// zero precision requests one bit.
    pub fn checked_mul(&self, rhs: &Self, p: u64, mode: RoundingMode) -> Result<Self> {
        let mut parts = Components::default();
        parts.multiply::<false, false>(self, rhs)?;
        parts.finish(p, mode)
    }

    /// Fused complex multiply-add `self * rhs + addend` with one final
    /// rounding per component. All three terms of each component
    /// participate in the same exact sum. See [`Self::checked_mul`].
    pub fn checked_fma(
        &self,
        rhs: &Self,
        addend: &Self,
        p: u64,
        mode: RoundingMode,
    ) -> Result<Self> {
        let mut parts = Components::default();
        parts.add(addend)?;
        parts.multiply::<false, false>(self, rhs)?;
        parts.finish(p, mode)
    }

    /// Sums a finite complex vector with one rounding per component.
    /// Empty sums give two positive zeros. Each component uses the zero
    /// sign conventions of [`Float::checked_sum`].
    pub fn checked_sum(xs: &[Self], p: u64, mode: RoundingMode) -> Result<Self> {
        Self::sum_iter(xs.iter(), p, mode)
    }

    pub(crate) fn sum_iter<'a>(
        xs: impl Iterator<Item = &'a Self>,
        p: u64,
        mode: RoundingMode,
    ) -> Result<Self> {
        let mut parts = Components::default();
        for x in xs {
            parts.add(x)?;
        }
        parts.finish(p, mode)
    }

    /// Bilinear dot product `Σ xs[k] * ys[k]` with one rounding per
    /// component. Use [`Self::checked_inner_product`] for a conjugated
    /// first argument. Unequal lengths or nonfinite components give
    /// [`Error::Domain`]. Empty vectors give two positive zeros.
    pub fn checked_dot(xs: &[Self], ys: &[Self], p: u64, mode: RoundingMode) -> Result<Self> {
        if xs.len() != ys.len() {
            return Err(Error::Domain);
        }
        Self::dot_pairs::<false>(xs.iter().zip(ys), p, mode)
    }

    /// Hermitian inner product `Σ conj(xs[k]) * ys[k]` with one final
    /// rounding per component. Errors are as for [`Self::checked_dot`].
    ///
    /// ```
    /// use puremp::{Complex as C, Float, RoundingMode::Nearest};
    /// let f = |x| Float::from_f64(x, 64, Nearest);
    /// let v = [C::new(f(3.), f(4.))];
    /// assert_eq!(C::checked_dot(&v, &v, 64, Nearest)?, C::new(f(-7.), f(24.)));
    /// assert_eq!(C::checked_inner_product(&v, &v, 64, Nearest)?, C::new(f(25.), f(0.)));
    /// assert_eq!(C::checked_norm(&v, 64, Nearest)?, f(5.));
    /// # Ok::<(), puremp::Error>(())
    /// ```
    pub fn checked_inner_product(
        xs: &[Self],
        ys: &[Self],
        p: u64,
        mode: RoundingMode,
    ) -> Result<Self> {
        if xs.len() != ys.len() {
            return Err(Error::Domain);
        }
        Self::dot_pairs::<true>(xs.iter().zip(ys), p, mode)
    }

    // Strided columns and reversed windows can lend entries directly.
    pub(crate) fn dot_pairs<'a, const CONJ: bool>(
        pairs: impl Iterator<Item = (&'a Self, &'a Self)>,
        p: u64,
        mode: RoundingMode,
    ) -> Result<Self> {
        let mut parts = Components::default();
        for (x, y) in pairs {
            parts.multiply::<CONJ, false>(x, y)?;
        }
        parts.finish(p, mode)
    }

    // Compute both orders of one Hermitian inner product. Directed
    // rounding of an imaginary part need not commute with negation.
    #[cfg(feature = "matrix")]
    pub(crate) fn inner_pair<'a>(
        pairs: impl Iterator<Item = (&'a Self, &'a Self)>,
        p: u64,
        mode: RoundingMode,
    ) -> Result<(Self, Self)> {
        use alloc::borrow::Cow;
        let mut parts = Components::default();
        for (x, y) in pairs {
            parts.multiply::<true, false>(x, y)?;
        }
        let re = parts.re.finish(p, mode, false)?.0;
        let mut im = parts.im;
        // A zero from exact cancellation has the same sign in both
        // orders. Only a sum of like-signed zeros changes its sign.
        let uniform_zero =
            im.dense.is_empty() && im.bins.is_empty() && (im.positive_zero ^ im.negative_zero);
        let mut sig = crate::Nat::zero();
        let (negative, exp) = im.collapse(&mut sig, p, mode, false)?;
        let reverse = if sig.is_zero() && !uniform_zero {
            negative
        } else {
            !negative
        };
        let a = Float::round_sig(negative, Cow::Borrowed(&sig), exp, p, mode)?.0;
        let b = Float::round_sig(reverse, Cow::Owned(sig), exp, p, mode)?.0;
        Ok((Self::new(re.clone(), a), Self::new(re, b)))
    }

    // Forward and backward substitution both need rhs - Σ a[k] x[k].
    // Negate terms at deposit time so no column or negated copy is needed.
    #[cfg(feature = "linalg")]
    pub(crate) fn residual_pairs<'a, const CONJ: bool>(
        &self,
        pairs: impl Iterator<Item = (&'a Self, &'a Self)>,
        p: u64,
    ) -> Result<Self> {
        let mut parts = Components::default();
        parts.add(self)?;
        for (a, b) in pairs {
            parts.multiply::<CONJ, true>(a, b)?;
        }
        parts.finish(p, RoundingMode::Nearest)
    }

    /// Squared Euclidean norm of a finite complex vector, `Σ |xs[k]|²`.
    /// Rounds the sum of all real and imaginary squares just once.
    pub fn checked_squared_norm(xs: &[Self], p: u64, mode: RoundingMode) -> Result<Float> {
        Self::norm_iter(xs.iter(), p, mode, false)
    }

    /// Euclidean norm of a finite complex vector. Computes the square
    /// root of the exact sum of squares with one final rounding. The
    /// squared norm need not fit the floating-point exponent range.
    /// An empty vector gives +0, a nonfinite input [`Error::Domain`].
    pub fn checked_norm(xs: &[Self], p: u64, mode: RoundingMode) -> Result<Float> {
        Self::norm_iter(xs.iter(), p, mode, true)
    }

    pub(crate) fn norm_iter<'a>(
        xs: impl Iterator<Item = &'a Self>,
        p: u64,
        mode: RoundingMode,
        root: bool,
    ) -> Result<Float> {
        let mut acc = Accumulator::default();
        let mut product = Product::default();
        for x in xs {
            for v in [&x.re, &x.im] {
                if !v.is_finite() {
                    return Err(Error::Domain);
                }
                product.accumulate_finite(&mut acc, v, Some(v), false);
            }
        }
        Ok(acc.finish(p, mode, root)?.0)
    }
}
