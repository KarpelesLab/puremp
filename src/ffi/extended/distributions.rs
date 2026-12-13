//! Immutable continuous probability distributions own copies of their parameters.
use super::*;
use crate::stats::{ChiSquared, FisherF, Normal, StudentT};

/// Immutable distribution with arbitrary-precision parameters.
pub struct PurempDistribution(Distribution);

enum Distribution {
    Normal(Normal),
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

macro_rules! evaluate {
    ($name:ident, $method:ident, $doc:literal) => {
        operation! {
            #[doc=$doc]
            fn $name(d: PurempDistribution, x: PurempFloat; precision: u64) -> PurempFloat {
                match d {
                    Distribution::Normal(v) => v.$method(x, precision),
                    Distribution::StudentT(v) => v.$method(x, precision),
                    Distribution::ChiSquared(v) => v.$method(x, precision),
                    Distribution::FisherF(v) => v.$method(x, precision),
                }.ok()
            }
        }
    };
}
evaluate!(
    puremp_distribution_pdf,
    pdf,
    "Density at a finite observation."
);
evaluate!(
    puremp_distribution_cdf,
    cdf,
    "Cumulative probability at a finite observation."
);
evaluate!(
    puremp_distribution_sf,
    sf,
    "Survival probability at a finite observation."
);
evaluate!(
    puremp_distribution_quantile,
    quantile,
    "Inverse CDF at a probability from zero through one."
);
evaluate!(
    puremp_distribution_isf,
    isf,
    "Inverse survival function at a probability from zero through one."
);
