//! Immutable continuous probability distributions own copies of their parameters.
use super::*;
use crate::stats::{ChiSquared, Exponential, FisherF, Normal, StudentT, Uniform};

/// Immutable distribution with arbitrary-precision parameters.
pub struct PurempDistribution(Distribution);

enum Distribution {
    Normal(Normal),
    Uniform(Uniform),
    Exponential(Exponential),
    StudentT(StudentT),
    ChiSquared(ChiSquared),
    FisherF(FisherF),
}

operation! {
    /// Normal distribution with finite mean and positive standard deviation.
    fn puremp_distribution_normal(mean: PurempFloat, std_dev: PurempFloat) -> PurempDistribution {
        Some(Distribution::Normal(Normal::new(mean.clone(),std_dev.clone()).ok()?))
    }
}
operation! {
    /// Uniform distribution over a finite interval with positive length.
    fn puremp_distribution_uniform(lower: PurempFloat, upper: PurempFloat) -> PurempDistribution {
        Some(Distribution::Uniform(Uniform::new(lower.clone(), upper.clone()).ok()?))
    }
}
operation! {
    /// Exponential distribution with a positive rate.
    fn puremp_distribution_exponential(rate: PurempFloat) -> PurempDistribution {
        Some(Distribution::Exponential(Exponential::new(rate.clone()).ok()?))
    }
}
operation! {
    /// Student's t distribution with positive degrees of freedom.
    fn puremp_distribution_student_t(df: PurempFloat) -> PurempDistribution {
        Some(Distribution::StudentT(StudentT::new(df.clone()).ok()?))
    }
}
operation! {
    /// Chi-squared distribution with positive degrees of freedom.
    fn puremp_distribution_chi_squared(df: PurempFloat) -> PurempDistribution {
        Some(Distribution::ChiSquared(ChiSquared::new(df.clone()).ok()?))
    }
}
operation! {
    /// F distribution with positive numerator and denominator degrees of freedom.
    fn puremp_distribution_fisher_f(numerator: PurempFloat, denominator: PurempFloat) -> PurempDistribution {
        Some(Distribution::FisherF(FisherF::new(numerator.clone(),denominator.clone()).ok()?))
    }
}

/// Releases an owned distribution. Null is ignored.
///
/// # Safety
/// A non-null pointer must be a live distribution handle and must not be reused.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn puremp_distribution_free(d: *mut PurempDistribution) {
    if !d.is_null() {
        drop(unsafe { Box::from_raw(d) });
    }
}

macro_rules! dispatch {
    ($d:ident, $method:ident, $($arg:expr),+) => {
        match $d {
            Distribution::Normal(v) => v.$method($($arg),+),
            Distribution::Uniform(v) => v.$method($($arg),+),
            Distribution::Exponential(v) => v.$method($($arg),+),
            Distribution::StudentT(v) => v.$method($($arg),+),
            Distribution::ChiSquared(v) => v.$method($($arg),+),
            Distribution::FisherF(v) => v.$method($($arg),+),
        }.ok()
    };
}

macro_rules! evaluate {
    ($name:ident, $method:ident, $rounded:ident, $checked:ident, $doc:literal) => {
        operation! {
            #[doc=$doc]
            fn $name(d: PurempDistribution, x: PurempFloat; precision: u64) -> PurempFloat {
                dispatch!(d, $method, x, precision)
            }
        }
        operation! {
            #[doc=concat!($doc, " Rounds in the requested mode or returns null if unresolved.")]
            fn $rounded(d: PurempDistribution, x: PurempFloat; precision: u64, rounding: c_int) -> PurempFloat {
                if !(0..=4).contains(&rounding) {
                    return None;
                }
                dispatch!(d, $checked, x, precision, rounding_from_c(rounding))
            }
        }
    };
}
evaluate!(
    puremp_distribution_pdf,
    pdf,
    puremp_distribution_pdf_rounded,
    checked_pdf,
    "Density at a finite observation."
);
evaluate!(
    puremp_distribution_cdf,
    cdf,
    puremp_distribution_cdf_rounded,
    checked_cdf,
    "Cumulative probability at a finite observation."
);
evaluate!(
    puremp_distribution_sf,
    sf,
    puremp_distribution_sf_rounded,
    checked_sf,
    "Survival probability at a finite observation."
);
evaluate!(
    puremp_distribution_quantile,
    quantile,
    puremp_distribution_quantile_rounded,
    checked_quantile,
    "Inverse CDF at a probability from zero through one."
);
evaluate!(
    puremp_distribution_isf,
    isf,
    puremp_distribution_isf_rounded,
    checked_isf,
    "Inverse survival function at a probability from zero through one."
);
