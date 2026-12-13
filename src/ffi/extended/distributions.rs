//! Immutable probability distributions own copies of their parameters.
use super::*;
use crate::stats::{
    Beta, Binomial, Cauchy, ChiSquared, Exponential, FisherF, Gamma, Geometric, Hypergeometric,
    LogNormal, Logistic, Multinomial, NegativeBinomial, Normal, Pareto, Poisson, StudentT, Uniform,
    Weibull,
};

mod fit;
pub use fit::*;

/// Immutable distribution with arbitrary-precision parameters.
pub struct PurempDistribution(Distribution);

enum Distribution {
    Normal(Normal),
    Uniform(Uniform),
    Exponential(Exponential),
    StudentT(StudentT),
    ChiSquared(ChiSquared),
    FisherF(FisherF),
    Gamma(Gamma),
    Beta(Beta),
    Weibull(Weibull),
    LogNormal(LogNormal),
    Cauchy(Cauchy),
    Logistic(Logistic),
    Pareto(Pareto),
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
            Distribution::Gamma(v) => v.$method($($arg),+),
            Distribution::Beta(v) => v.$method($($arg),+),
            Distribution::Weibull(v) => v.$method($($arg),+),
            Distribution::LogNormal(v) => v.$method($($arg),+),
            Distribution::Cauchy(v) => v.$method($($arg),+),
            Distribution::Pareto(v) => v.$method($($arg),+),
            Distribution::Logistic(v) => v.$method($($arg),+),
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
operation! {
    /// Gamma distribution with positive shape and scale.
    fn puremp_distribution_gamma(shape:PurempFloat, scale:PurempFloat) -> PurempDistribution {
        Some(Distribution::Gamma(Gamma::new(shape.clone(), scale.clone()).ok()?))
    }
}
operation! {
    /// Beta distribution on the unit interval with positive shapes.
    fn puremp_distribution_beta(alpha:PurempFloat, beta:PurempFloat) -> PurempDistribution {
        Some(Distribution::Beta(Beta::new(alpha.clone(), beta.clone()).ok()?))
    }
}
operation! {
    /// Weibull distribution with positive shape and scale.
    fn puremp_distribution_weibull(shape:PurempFloat, scale:PurempFloat) -> PurempDistribution {
        Some(Distribution::Weibull(Weibull::new(shape.clone(), scale.clone()).ok()?))
    }
}
operation! {
    /// Lognormal distribution with log mean mu and log standard deviation sigma.
    fn puremp_distribution_log_normal(mu:PurempFloat, sigma:PurempFloat) -> PurempDistribution {
        Some(Distribution::LogNormal(LogNormal::new(mu.clone(), sigma.clone()).ok()?))
    }
}
operation! {
    /// Cauchy distribution with finite location and positive scale.
    fn puremp_distribution_cauchy(location:PurempFloat, scale:PurempFloat) -> PurempDistribution {
        Some(Distribution::Cauchy(Cauchy::new(location.clone(), scale.clone()).ok()?))
    }
}
operation! {
    /// Logistic distribution with finite location and positive scale.
    fn puremp_distribution_logistic(location:PurempFloat, scale:PurempFloat) -> PurempDistribution {
        Some(Distribution::Logistic(Logistic::new(location.clone(), scale.clone()).ok()?))
    }
}
operation! {
    /// Type I Pareto distribution with positive minimum and shape.
    fn puremp_distribution_pareto(minimum:PurempFloat, shape:PurempFloat) -> PurempDistribution {
        Some(Distribution::Pareto(Pareto::new(minimum.clone(), shape.clone()).ok()?))
    }
}
evaluate!(
    puremp_distribution_logpdf,
    logpdf,
    puremp_distribution_logpdf_rounded,
    checked_logpdf,
    "Log density at a finite observation."
);
evaluate!(
    puremp_distribution_logcdf,
    logcdf,
    puremp_distribution_logcdf_rounded,
    checked_logcdf,
    "Log cumulative probability at a finite observation."
);
evaluate!(
    puremp_distribution_logsf,
    logsf,
    puremp_distribution_logsf_rounded,
    checked_logsf,
    "Log survival probability at a finite observation."
);

/// A probability distribution on nonnegative counts.
pub struct PurempDiscrete(Discrete);

enum Discrete {
    Binomial(Binomial),
    Poisson(Poisson),
    NegativeBinomial(NegativeBinomial),
    Geometric(Geometric),
    Hypergeometric(Hypergeometric),
}

/// Releases a discrete distribution. Null is ignored.
///
/// # Safety
/// A non-null handle must be live and must not be reused after this call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn puremp_discrete_free(handle: *mut PurempDiscrete) {
    if !handle.is_null() {
        drop(unsafe { Box::from_raw(handle) });
    }
}

operation! {
    /// Binomial with success probability p and n trials.
    fn puremp_discrete_binomial(p:PurempFloat; n:u64) -> PurempDiscrete {
        Some(Discrete::Binomial(Binomial::new(n,p.clone()).ok()?))
    }
}
operation! {
    /// Poisson with a nonnegative rate.
    fn puremp_discrete_poisson(rate:PurempFloat) -> PurempDiscrete {
        Some(Discrete::Poisson(Poisson::new(rate.clone()).ok()?))
    }
}
operation! {
    /// Number of failures before r successes with probability p per trial.
    fn puremp_discrete_negative_binomial(r:PurempFloat,p:PurempFloat) -> PurempDiscrete {
        Some(Discrete::NegativeBinomial(NegativeBinomial::new(r.clone(),p.clone()).ok()?))
    }
}
operation! {
    /// Failures before the first success with probability p per trial.
    fn puremp_discrete_geometric(p:PurempFloat) -> PurempDiscrete {
        Some(Discrete::Geometric(Geometric::new(p.clone()).ok()?))
    }
}

/// Successes among draws from a finite population without replacement.
/// Returns null when either successes or draws exceeds the population.
#[unsafe(no_mangle)]
pub extern "C" fn puremp_discrete_hypergeometric(
    population: u64,
    successes: u64,
    draws: u64,
) -> *mut PurempDiscrete {
    catch_pointer(|| {
        let law = Hypergeometric::new(population, successes, draws).ok()?;
        Some(Box::into_raw(Box::new(PurempDiscrete(
            Discrete::Hypergeometric(law),
        ))))
    })
}

macro_rules! count_law {
    ($d:ident,$method:ident,$($arg:expr),+) => {
        match $d {
            Discrete::Binomial(law) => law.$method($($arg),+),
            Discrete::Geometric(law) => law.$method($($arg),+),
            Discrete::Hypergeometric(law) => law.$method($($arg),+),
            Discrete::Poisson(law) => law.$method($($arg),+),
            Discrete::NegativeBinomial(law) => law.$method($($arg),+),
        }.ok()
    };
}
macro_rules! count_op {
    ($name:ident,$method:ident) => {
        operation! {
            #[doc=concat!("Rounds the result of `", stringify!($method), "` at count k.")]
            fn $name(d:PurempDiscrete; k:u64,precision:u64,rounding:c_int) -> PurempFloat {
                if !(0..=4).contains(&rounding) || precision==0 || precision>=1<<30 {return None;}
                count_law!(d,$method,k,precision,rounding_from_c(rounding))
            }
        }
    };
}
count_op!(puremp_discrete_pmf, checked_pmf);
count_op!(puremp_discrete_logpmf, checked_logpmf);
count_op!(puremp_discrete_cdf, checked_cdf);
count_op!(puremp_discrete_sf, checked_sf);
count_op!(puremp_discrete_logcdf, checked_logcdf);
count_op!(puremp_discrete_logsf, checked_logsf);

operation! {
    /// Least count with cumulative probability at least q.
    fn puremp_discrete_quantile(d:PurempDiscrete,q:PurempFloat) -> PurempInt {
        count_law!(d,quantile,q).map(Int::from_u64)
    }
}
operation! {
    /// Least count with survival probability at most q.
    fn puremp_discrete_isf(d:PurempDiscrete,q:PurempFloat) -> PurempInt {
        count_law!(d,isf,q).map(Int::from_u64)
    }
}

mod inference;
pub use inference::*;
