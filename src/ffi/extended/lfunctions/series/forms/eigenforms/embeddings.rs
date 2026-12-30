//! Real level-one eigenforms ordered by increasing T₂ eigenvalue.
use super::*;
use crate::lfunctions::HeckeEmbeddings;

/// Cached certified real embeddings of normalized Hecke eigenforms.
pub struct PurempHeckeEmbeddings(HeckeEmbeddings);
aggregate::release!(puremp_hecke_embeddings_free, PurempHeckeEmbeddings);

operation! {
    /// Isolate the roots and copy the exact table for queries at the requested precision.
    fn puremp_hecke_eigenforms_real_embeddings(f: PurempHeckeEigenforms; precision: u64) -> PurempHeckeEmbeddings {
        f.real_embeddings(precision).ok()
    }
}
inspect!(
    puremp_hecke_embeddings_weight(p: PurempHeckeEmbeddings) -> u32,
    u32::MAX,
    p.weight(),
    "Weight, or UINT32_MAX on error."
);
inspect!(
    puremp_hecke_embeddings_dimension(p: PurempHeckeEmbeddings) -> usize,
    usize::MAX,
    p.dimension(),
    "Number of embeddings, or SIZE_MAX on error."
);
inspect!(
    puremp_hecke_embeddings_through(p: PurempHeckeEmbeddings) -> usize,
    usize::MAX,
    p.through(),
    "Last precomputed exponent, or SIZE_MAX on error."
);
inspect!(
    puremp_hecke_embeddings_precision(p: PurempHeckeEmbeddings) -> u64,
    0,
    p.precision(),
    "Precision in bits, or zero on error."
);
operation! {
    /// Correctly rounded T₂ eigenvalue for the given zero-based embedding.
    fn puremp_hecke_embeddings_eigenvalue(p: PurempHeckeEmbeddings; index: usize, rounding: c_int) -> PurempFloat {
        p.checked_eigenvalue(index, checked_mode(p.precision(), rounding)?).ok()
    }
}
operation! {
    /// Correctly rounded coefficient of qⁿ for the given zero-based embedding.
    fn puremp_hecke_embeddings_coefficient(p: PurempHeckeEmbeddings; index: usize, n: usize, rounding: c_int) -> PurempFloat {
        p.checked_coefficient(index, n, checked_mode(p.precision(), rounding)?).ok()
    }
}
operation! {
    /// Tight directed endpoints of the coefficient of qⁿ.
    fn puremp_hecke_embeddings_coefficient_interval(p: PurempHeckeEmbeddings; index: usize, n: usize) -> PurempInterval {
        p.coefficient_interval(index, n).ok()
    }
}
operation! {
    /// A row of coefficients of qⁿ in order of increasing T₂ eigenvalue.
    fn puremp_hecke_embeddings_conjugates(p: PurempHeckeEmbeddings; n: usize, rounding: c_int) -> PurempFMatrix {
        float_row(p.checked_conjugates(n, checked_mode(p.precision(), rounding)?).ok()?)
    }
}
