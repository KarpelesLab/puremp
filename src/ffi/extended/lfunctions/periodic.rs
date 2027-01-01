//! Periodic Dirichlet series. Each complex number occupies a matrix column.
use super::*;
use crate::lfunctions::PeriodicDirichletSeries;

/// A periodic Dirichlet series with exact Gaussian rational coefficients.
pub struct PurempPeriodicDirichletSeries(PeriodicDirichletSeries);
aggregate::release!(
    puremp_periodic_dirichlet_series_free,
    PurempPeriodicDirichletSeries
);

operation! {
    /// Copy one real row or two rows containing the real and imaginary parts of a period.
    fn puremp_periodic_dirichlet_series_new(m: PurempMatrix) -> PurempPeriodicDirichletSeries {
        check_modulus(m.cols()).ok()?;
        match m.rows() {
            1 => PeriodicDirichletSeries::from_rationals(m.as_slice().to_vec()).ok(),
            2 => {
                let (re, im) = m.as_slice().split_at(m.cols());
                let v = re.iter().zip(im).map(|(x, y)| Complex::new(x.clone(), y.clone()));
                PeriodicDirichletSeries::from_complex(v.collect()).ok()
            }
            _ => None,
        }
    }
}

operation! {
    /// Construct the series of a real or quartic character.
    fn puremp_periodic_dirichlet_series_from_character(c: PurempCharacter) -> PurempPeriodicDirichletSeries {
        PeriodicDirichletSeries::from_character(c).ok()
    }
}

inspect!(
    puremp_periodic_dirichlet_series_period(f: PurempPeriodicDirichletSeries) -> usize,
    0,
    f.period(),
    "Least positive period, or zero on error."
);
inspect!(
    puremp_periodic_dirichlet_series_is_real(f: PurempPeriodicDirichletSeries) -> c_int,
    -1,
    f.is_real().into(),
    "One for a real sequence, zero otherwise, −1 on error."
);

fn columns(values: &[Complex<Rational>]) -> Option<Matrix<Rational>> {
    let mut v = Vec::new();
    v.try_reserve_exact(2 * values.len()).ok()?;
    v.extend(values.iter().map(|z| z.re.clone()));
    v.extend(values.iter().map(|z| z.im.clone()));
    Matrix::try_new(2, values.len(), v)
}

operation! {
    /// Copy a(n) at positive index n.
    fn puremp_periodic_dirichlet_series_coefficient(f: PurempPeriodicDirichletSeries; n: usize) -> PurempMatrix {
        columns(core::slice::from_ref(f.coefficient(n)?))
    }
}
operation! {
    /// Copy one shortest period, starting at n=1.
    fn puremp_periodic_dirichlet_series_coefficients(f: PurempPeriodicDirichletSeries) -> PurempMatrix {
        columns(f.coefficients())
    }
}
operation! {
    /// The residue at s=1 is the mean of one period.
    fn puremp_periodic_dirichlet_series_residue(f: PurempPeriodicDirichletSeries) -> PurempMatrix {
        columns(core::slice::from_ref(f.residue()))
    }
}
operation! {
    /// Exact continuation at s=−n.
    fn puremp_periodic_dirichlet_series_value_at_nonpositive(f: PurempPeriodicDirichletSeries; n: u64) -> PurempMatrix {
        let z = f.value_at_nonpositive(n).ok()?;
        Matrix::try_new(2, 1, alloc::vec![z.re, z.im])
    }
}

evaluate!(
    puremp_periodic_dirichlet_series_value(
        f: PurempPeriodicDirichletSeries,
        s: PurempFloat,
    ) -> PurempFloat,
    PeriodicDirichletSeries::checked_value
);
evaluate!(
    puremp_periodic_dirichlet_series_derivative(
        f: PurempPeriodicDirichletSeries,
        s: PurempFloat,
    ) -> PurempFloat,
    PeriodicDirichletSeries::checked_derivative
);
evaluate!(
    puremp_periodic_dirichlet_series_regularized(
        f: PurempPeriodicDirichletSeries,
        s: PurempFloat,
    ) -> PurempFloat,
    PeriodicDirichletSeries::checked_regularized
);
evaluate!(
    puremp_periodic_dirichlet_series_regularized_derivative(
        f: PurempPeriodicDirichletSeries,
        s: PurempFloat,
    ) -> PurempFloat,
    PeriodicDirichletSeries::checked_regularized_derivative
);
evaluate!(
    puremp_periodic_dirichlet_series_complex_value(
        f: PurempPeriodicDirichletSeries,
        s: PurempComplex,
    ) -> PurempComplex,
    PeriodicDirichletSeries::checked_complex_value
);
evaluate!(
    puremp_periodic_dirichlet_series_complex_derivative(
        f: PurempPeriodicDirichletSeries,
        s: PurempComplex,
    ) -> PurempComplex,
    PeriodicDirichletSeries::checked_complex_derivative
);
evaluate!(
    puremp_periodic_dirichlet_series_complex_regularized(
        f: PurempPeriodicDirichletSeries,
        s: PurempComplex,
    ) -> PurempComplex,
    PeriodicDirichletSeries::checked_complex_regularized
);
evaluate!(
    puremp_periodic_dirichlet_series_complex_regularized_derivative(
        f: PurempPeriodicDirichletSeries,
        s: PurempComplex,
    ) -> PurempComplex,
    PeriodicDirichletSeries::checked_complex_regularized_derivative
);

evaluate!(puremp_periodic_dirichlet_series_laurent(f: PurempPeriodicDirichletSeries; n: usize) -> PurempFMatrix,
    PeriodicDirichletSeries::checked_laurent);
operation! {
    /// Regular coefficients at one, with real and imaginary rows.
    fn puremp_periodic_dirichlet_series_complex_laurent(
        f: PurempPeriodicDirichletSeries; n: usize, precision: u64, rounding: c_int
    ) -> PurempFMatrix {
        let mode = checked_mode(precision, rounding)?;
        analytic::complex_columns(f.checked_complex_laurent(n, precision, mode).ok()?)
    }
}

fn pair((value, derivative): (C, C)) -> Option<Matrix<Float>> {
    let a = aggregate::complex(value)?;
    let b = aggregate::complex(derivative)?;
    Matrix::try_new(2, 2, alloc::vec![a.re, b.re, a.im, b.im])
}

operation! {
    /// Value and derivative as two columns of real and imaginary parts.
    fn puremp_periodic_dirichlet_series_complex_value_and_derivative(
        f: PurempPeriodicDirichletSeries, s: PurempComplex; precision: u64, rounding: c_int
    ) -> PurempFMatrix {
        let mode = checked_mode(precision, rounding)?;
        pair(f.checked_complex_value_and_derivative(s, precision, mode).ok()?)
    }
}
operation! {
    /// Regularized value and derivative as two columns of real and imaginary parts.
    fn puremp_periodic_dirichlet_series_complex_regularized_and_derivative(
        f: PurempPeriodicDirichletSeries, s: PurempComplex; precision: u64, rounding: c_int
    ) -> PurempFMatrix {
        let mode = checked_mode(precision, rounding)?;
        pair(f.checked_complex_regularized_and_derivative(s, precision, mode).ok()?)
    }
}
