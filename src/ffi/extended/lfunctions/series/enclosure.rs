//! Conditional tail estimates for real and complex Dirichlet series.
use super::*;
use crate::Interval;

/// A rectangular enclosure with independent real and imaginary intervals.
pub struct PurempComplexInterval(pub(super) Complex<Interval>);
aggregate::release!(puremp_complex_interval_free, PurempComplexInterval);

operation! {
    /// An independent copy of the real enclosure.
    fn puremp_complex_interval_real(z:PurempComplexInterval) -> PurempInterval {
        Some(z.re.clone())
    }
}
operation! {
    /// An independent copy of the imaginary enclosure.
    fn puremp_complex_interval_imag(z:PurempComplexInterval) -> PurempInterval {
        Some(z.im.clone())
    }
}
operation! {
    /// Assumes |a(n)| ≤ bound · n^growth beyond the supplied prefix.
    fn puremp_dirichlet_series_enclose_sum(
        a:PurempDirichletSeries, s:PurempFloat, bound:PurempRat;
        growth:i32, precision:u64
    ) -> PurempInterval {
        aggregate::interval(a.enclose_sum(s,bound,growth,precision).ok()?)
    }
}
operation! {
    /// Assumes |a(n)| ≤ bound · n^growth beyond the supplied prefix.
    fn puremp_dirichlet_series_enclose_complex_sum(
        a:PurempDirichletSeries, s:PurempComplex, bound:PurempRat;
        growth:i32, precision:u64
    ) -> PurempComplexInterval {
        let v = a.enclose_complex_sum(s,bound,growth,precision).ok()?;
        Some(Complex::new(aggregate::interval(v.re)?, aggregate::interval(v.im)?))
    }
}
operation! {
    /// Enclose the first derivative assuming the same coefficient bound.
    fn puremp_dirichlet_series_enclose_sum_derivative(
        a:PurempDirichletSeries, s:PurempFloat, bound:PurempRat;
        growth:i32, precision:u64
    ) -> PurempInterval {
        aggregate::interval(a.enclose_sum_derivative(s,bound,growth,precision).ok()?)
    }
}
operation! {
    /// Enclose the complex derivative assuming the same coefficient bound.
    fn puremp_dirichlet_series_enclose_complex_sum_derivative(
        a:PurempDirichletSeries, s:PurempComplex, bound:PurempRat;
        growth:i32, precision:u64
    ) -> PurempComplexInterval {
        let v = a.enclose_complex_sum_derivative(s,bound,growth,precision).ok()?;
        Some(Complex::new(aggregate::interval(v.re)?, aggregate::interval(v.im)?))
    }
}
