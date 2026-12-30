//! Conditional enclosures in a half-plane of absolute convergence.
use super::{
    B, C, DirichletSeries, Down, Error, Evaluation, Float, Nearest, Rational, Result, Up, work,
};
use crate::{Complex, Interval};

impl DirichletSeries {
    /// Enclose the infinite sum ∑ a(n)n^(−s), **assuming** that
    /// |a(n)| ≤ bound · n^growth for all n after this table.
    ///
    /// A nonzero bound requires s > growth + 1. A zero bound means
    /// all omitted terms vanish, so the finite polynomial is enclosed
    /// for any real s in the [`Self::checked_partial_sum`] range.
    pub fn enclose_sum(
        &self,
        s: &Float,
        bound: &Rational,
        growth: i32,
        p: u64,
    ) -> Result<Interval> {
        let s = C::new(s.clone(), Float::zero(1));
        Ok(self.enclose_complex_sum(&s, bound, growth, p)?.re)
    }

    /// Enclose the real and imaginary parts of the infinite sum,
    /// **assuming** |a(n)| ≤ bound · n^growth for every omitted index.
    /// The caller is responsible for this bound. Its validity cannot
    /// be deduced from a finite coefficient table.
    ///
    /// Negative bounds and, for positive bounds, Re(s) ≤ growth + 1
    /// give [`Error::Domain`]. A zero bound encloses the finite polynomial.
    /// The precision and argument limits of [`Self::checked_complex_partial_sum`]
    /// apply. A wide interval is a valid result.
    pub fn enclose_complex_sum(
        &self,
        s: &C,
        bound: &Rational,
        growth: i32,
        p: u64,
    ) -> Result<Complex<Interval>> {
        self.enclose::<false>(s, bound, growth, p)
    }

    /// Enclose the first derivative of the infinite series at real s,
    /// assuming the coefficient bound of [`Self::enclose_sum`]. The
    /// logarithmic weight is included in the tail estimate.
    pub fn enclose_sum_derivative(
        &self,
        s: &Float,
        bound: &Rational,
        growth: i32,
        p: u64,
    ) -> Result<Interval> {
        let s = C::new(s.clone(), Float::zero(1));
        Ok(self
            .enclose_complex_sum_derivative(&s, bound, growth, p)?
            .re)
    }

    /// Enclose both components of the first derivative of the infinite
    /// series. The caller must guarantee `|a(n)| ≤ bound · n^growth`
    /// at every omitted index. The conditions and errors of
    /// [`Self::enclose_complex_sum`] apply.
    pub fn enclose_complex_sum_derivative(
        &self,
        s: &C,
        bound: &Rational,
        growth: i32,
        p: u64,
    ) -> Result<Complex<Interval>> {
        self.enclose::<true>(s, bound, growth, p)
    }

    fn enclose<const DERIVATIVE: bool>(
        &self,
        s: &C,
        bound: &Rational,
        growth: i32,
        p: u64,
    ) -> Result<Complex<Interval>> {
        let w = work(s, p)?;
        if bound.is_negative() {
            return Err(Error::Domain);
        }
        let tail = if bound.is_zero() {
            Float::zero(w)
        } else {
            // Put δ = Re(s) − growth − 1 and M = N + 1. The first
            // omitted term and the integral from M to infinity bound
            // the tail by C M^(−δ) (1/M + 1/δ). Every factor decreases
            // with δ or is constant. M = 1 covers the empty table.
            let threshold = Float::from_f64(f64::from(growth) + 1., w, Nearest);
            if s.re <= threshold {
                return Err(Error::Domain);
            }
            let delta = s.re.sub(&threshold, w, Down);
            let first = B::integer(self.through() as u64 + 1, w).lo;
            let one = B::integer(1, w).lo;
            let scale = first.checked_pow(&delta.neg(), w, Up)?;
            let reciprocal = one.checked_div(&delta, w, Up)?;
            let mut sum = one.checked_div(&first, w, Up)?.add(&reciprocal, w, Up);
            if DERIVATIVE {
                // Write ln n = ln M + ln(n/M). For n>M, n−1≤x≤n
                // implies ln(n/M) ≤ ln(x/M) + 1/M. Integrating the
                // second term with x^(−1−δ) adds M^(−δ)(1/δ²+1/(Mδ)).
                let factor = first.checked_ln(w, Up)?.add(&reciprocal, w, Up);
                sum = sum.checked_mul(&factor, w, Up)?;
            }
            Float::from_rational(bound, w, Up)
                .checked_mul(&scale, w, Up)?
                .checked_mul(&sum, w, Up)?
        };
        let (x, y) = Evaluation::evaluate::<DERIVATIVE>(self.coefficients(), s, w)?;
        let widen = |v: B| {
            let b = v.widen(&tail);
            Interval::new(b.lo.round(p, Down), b.hi.round(p, Up), p)
        };
        let im = if s.im.is_zero() {
            Interval::point(Float::zero(p))
        } else {
            widen(y)
        };
        Ok(Complex::new(widen(x), im))
    }
}
