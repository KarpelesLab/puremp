//! Exact Manin relations and critical values of Hecke translates.
use super::*;
use crate::lfunctions::{CriticalPeriods, HeckePeriodRelations, ManinRelations};

/// Integral equations on the even and odd completed critical values.
pub struct PurempManinRelations(ManinRelations);
/// Exact critical ratios of a rational level-one T₂ eigenform.
pub struct PurempCriticalPeriods(CriticalPeriods);
aggregate::release!(puremp_manin_relations_free, PurempManinRelations);
aggregate::release!(puremp_critical_periods_free, PurempCriticalPeriods);

fn integer_matrix(m: &Matrix<Int>) -> Option<RatMatrix> {
    let data = m.as_slice().iter().cloned().map(Rational::from).collect();
    Matrix::try_new(m.rows(), m.cols(), data)
}

// The kernel of a full-column-rank system still has a known ambient
// dimension. Keep that column count even when there are no basis vectors.
fn kernel(rows: Vec<Vec<Rational>>, cols: usize) -> Option<RatMatrix> {
    Matrix::try_new(rows.len(), cols, rows.into_iter().flatten().collect())
}

constructor!(
    puremp_manin_relations_new(weight: u32) -> PurempManinRelations,
    ManinRelations::new
);
inspect!(
    puremp_manin_relations_weight(a: PurempManinRelations) -> u32,
    u32::MAX,
    a.weight(),
    "Weight, or UINT32_MAX on error."
);
operation! {
    /// Equations on the odd critical integers.
    fn puremp_manin_relations_odd(a: PurempManinRelations) -> PurempMatrix {
        integer_matrix(a.odd())
    }
}
operation! {
    /// Equations on the even critical integers.
    fn puremp_manin_relations_even(a: PurempManinRelations) -> PurempMatrix {
        integer_matrix(a.even())
    }
}
operation! {
    /// One row per basis vector of the kernel for odd critical integers.
    fn puremp_manin_relations_odd_kernel(a: PurempManinRelations) -> PurempMatrix {
        kernel(a.odd_kernel(), a.odd().cols())
    }
}
operation! {
    /// One row per basis vector of the kernel for even critical integers.
    fn puremp_manin_relations_even_kernel(a: PurempManinRelations) -> PurempMatrix {
        kernel(a.even_kernel(), a.even().cols())
    }
}

operation! {
    /// Exact period ratios of a nonzero rational T₂ eigenform.
    fn puremp_level_one_cusp_form_critical_periods(f: PurempLevelOneCuspForm) -> PurempCriticalPeriods {
        f.critical_periods().ok()
    }
}
inspect!(
    puremp_critical_periods_weight(a: PurempCriticalPeriods) -> u32,
    u32::MAX,
    a.weight(),
    "Weight, or UINT32_MAX on error."
);
operation! {
    /// Eigenvalue of T₂.
    fn puremp_critical_periods_t2_eigenvalue(a: PurempCriticalPeriods) -> PurempInt {
        Some(a.t2_eigenvalue().clone())
    }
}
operation! {
    /// Ratios of completed values to their parity reference, starting with s = 1.
    fn puremp_critical_periods_ratios(a: PurempCriticalPeriods) -> PurempMatrix {
        Matrix::try_new(1, a.ratios().len(), a.ratios().to_vec())
    }
}
operation! {
    /// Λ(f,s) divided by Λ(f,1) for odd s or Λ(f,2) for even s.
    fn puremp_critical_periods_ratio(a: PurempCriticalPeriods; s: u32) -> PurempRat {
        a.ratio(s).cloned()
    }
}
operation! {
    /// Λ(f,s) divided by Λ(f,t) for critical integers of the same parity.
    fn puremp_critical_periods_quotient(a: PurempCriticalPeriods; s: u32, t: u32) -> PurempRat {
        a.quotient(s, t).ok()
    }
}
operation! {
    /// L(f,s) divided by (2π)^(s−t) L(f,t) for critical integers of the same parity.
    fn puremp_critical_periods_scaled_l_quotient(a: PurempCriticalPeriods; s: u32, t: u32) -> PurempRat {
        a.scaled_l_quotient(s, t).ok()
    }
}
operation! {
    /// Normalized even period polynomial in increasing power order.
    fn puremp_critical_periods_even_polynomial(a: PurempCriticalPeriods) -> PurempMatrix {
        let poly = a.even_polynomial();
        Matrix::try_new(1, poly.coeffs().len(), poly.coeffs().to_vec())
    }
}
operation! {
    /// Normalized odd period polynomial in increasing power order.
    fn puremp_critical_periods_odd_polynomial(a: PurempCriticalPeriods) -> PurempMatrix {
        let poly = a.odd_polynomial();
        Matrix::try_new(1, poly.coeffs().len(), poly.coeffs().to_vec())
    }
}

/// Exact critical periods in terms of reference periods of Hecke translates.
pub struct PurempHeckePeriodRelations(HeckePeriodRelations);
aggregate::release!(
    puremp_hecke_period_relations_free,
    PurempHeckePeriodRelations
);

constructor!(
    puremp_hecke_period_relations_new(weight: u32) -> PurempHeckePeriodRelations,
    HeckePeriodRelations::new
);
inspect!(
    puremp_hecke_period_relations_weight(h: PurempHeckePeriodRelations) -> u32,
    u32::MAX,
    h.weight(),
    "Weight, or UINT32_MAX on error."
);
inspect!(
    puremp_hecke_period_relations_dimension(h: PurempHeckePeriodRelations) -> usize,
    usize::MAX,
    h.dimension(),
    "Dimension of the cusp space, or SIZE_MAX on error."
);
operation! {
    /// Integral matrix of T₂ on the cusp space, with basis images in columns.
    fn puremp_hecke_period_relations_t2_matrix(h: PurempHeckePeriodRelations) -> PurempMatrix {
        integer_matrix(h.t2_matrix())
    }
}
operation! {
    /// Rational coefficients indexed by s−1 and the exponent of T₂.
    fn puremp_hecke_period_relations_matrix(h: PurempHeckePeriodRelations) -> PurempMatrix {
        Some(h.matrix().clone())
    }
}
operation! {
    /// One row of rational coefficients at critical integer s.
    fn puremp_hecke_period_relations_coefficients(h: PurempHeckePeriodRelations; s: u32) -> PurempMatrix {
        let c = h.coefficients(s)?;
        Matrix::try_new(1, c.len(), c.to_vec())
    }
}
operation! {
    /// Combination g of T₂ translates with Λ(g,1) or Λ(g,2) equal to Λ(f,s).
    fn puremp_hecke_period_relations_reference_form(h: PurempHeckePeriodRelations, f: PurempLevelOneCuspForm; s: u32) -> PurempLevelOneCuspForm {
        h.reference_form(f, s).ok()
    }
}
