//! Level-one Hecke traces and exact normalized eigenform tables.
use super::*;
use crate::{Poly, lfunctions::HeckeEigenforms};

mod embeddings;
pub use embeddings::*;

operation! {
    /// Cusp form with nth Fourier coefficient Tr(Tₙ).
    fn puremp_modular_form_basis_cusp_trace_form(b: PurempModularFormBasis) -> PurempLevelOneCuspForm {
        b.cusp_trace_form().ok()
    }
}
operation! {
    /// Trace of the product Tₘ Tₙ.
    fn puremp_modular_form_basis_cusp_hecke_product_trace(b: PurempModularFormBasis; m: usize, n: usize) -> PurempInt {
        b.cusp_hecke_product_trace(m,n).ok()
    }
}
operation! {
    /// One row of traces of Tₘʲ starting at j = 0.
    fn puremp_modular_form_basis_cusp_hecke_power_traces(b: PurempModularFormBasis; m: usize, through: usize) -> PurempMatrix {
        integer_row(b.cusp_hecke_power_traces(m,through).ok()?.into_iter())
    }
}
operation! {
    /// The nth coefficient of a rational cusp form at a smooth index.
    fn puremp_level_one_cusp_form_coefficient(f: PurempLevelOneCuspForm; n: usize) -> PurempRat {
        f.coefficient(n).ok()
    }
}

/// Normalized level-one eigenforms parametrized by the eigenvalue of T₂.
pub struct PurempHeckeEigenforms(HeckeEigenforms);
aggregate::release!(puremp_hecke_eigenforms_free, PurempHeckeEigenforms);

operation! {
    /// Construct all eigenforms of a nonempty cusp space through the basis order.
    fn puremp_modular_form_basis_cusp_eigenforms(b: PurempModularFormBasis) -> PurempHeckeEigenforms {
        b.cusp_eigenforms().ok()
    }
}
inspect!(
    puremp_hecke_eigenforms_weight(f: PurempHeckeEigenforms) -> u32,
    u32::MAX,
    f.weight(),
    "Weight, or UINT32_MAX on error."
);
inspect!(
    puremp_hecke_eigenforms_dimension(f: PurempHeckeEigenforms) -> usize,
    usize::MAX,
    f.dimension(),
    "Number of normalized eigenforms, or SIZE_MAX on error."
);
inspect!(
    puremp_hecke_eigenforms_through(f: PurempHeckeEigenforms) -> usize,
    usize::MAX,
    f.through(),
    "Last precomputed exponent, or SIZE_MAX on error."
);
operation! {
    /// Ascending coefficient row of the characteristic polynomial χ of T₂.
    fn puremp_hecke_eigenforms_polynomial(f: PurempHeckeEigenforms) -> PurempMatrix {
        integer_row(f.polynomial().coeffs().iter().cloned())
    }
}
operation! {
    /// Ascending coefficient row of the common denominator χ′.
    fn puremp_hecke_eigenforms_denominator(f: PurempHeckeEigenforms) -> PurempMatrix {
        integer_row(f.denominator().coeffs().iter().cloned())
    }
}
operation! {
    /// One numerator row per cusp basis vector.
    fn puremp_hecke_eigenforms_coordinate_numerators(f: PurempHeckeEigenforms) -> PurempMatrix {
        integer_matrix(f.coordinate_numerators())
    }
}

// Keep a fixed width d even when the polynomial is zero. This makes
// the nth table row agree with an individually requested numerator.
fn table(rows: &[Poly<Int>], d: usize) -> Option<RatMatrix> {
    let mut data = Vec::new();
    data.try_reserve_exact(rows.len().checked_mul(d)?).ok()?;
    for p in rows {
        let end = data.len() + d;
        data.extend(p.coeffs().iter().cloned().map(Rational::from));
        data.resize(end, Rational::ZERO);
    }
    Matrix::try_new(rows.len(), d, data)
}

operation! {
    /// Numerators of Fourier coefficients, starting with the zero constant term.
    fn puremp_hecke_eigenforms_coefficient_numerators(f: PurempHeckeEigenforms) -> PurempMatrix {
        table(f.coefficient_numerators(),f.dimension())
    }
}
operation! {
    /// One numerator row for the nth Fourier coefficient, also beyond the table.
    fn puremp_hecke_eigenforms_coefficient_numerator(f: PurempHeckeEigenforms; n: usize) -> PurempMatrix {
        table(&[f.coefficient_numerator(n).ok()?],f.dimension())
    }
}
