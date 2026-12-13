//! Maximum likelihood estimates from borrowed observations.
use super::*;
use alloc::vec::Vec;

// SAFETY: Non-null data points to len initialized items, valid for the
// duration of the call. All likelihood fits require nonempty samples.
unsafe fn observations<'a, T>(data: *const T, len: usize) -> Option<&'a [T]> {
    if data.is_null() || len == 0 || len > isize::MAX as usize / size_of::<T>() {
        return None;
    }
    Some(unsafe { core::slice::from_raw_parts(data, len) })
}

// SAFETY: In addition to the array validity requirements of observations,
// every non-null element must be a live float handle.
pub(super) unsafe fn floats(data: *const *const PurempFloat, len: usize) -> Option<Vec<Float>> {
    let mut values = Vec::new();
    let inputs = unsafe { observations(data, len) }?;
    values.try_reserve_exact(len).ok()?;
    for &handle in inputs {
        values.push(unsafe { handle.as_ref() }?.0.clone());
    }
    Some(values)
}

macro_rules! continuous_fit {
    ($name:ident, $law:ident) => {
        #[doc=concat!("Returns a fitted ",stringify!($law)," distribution or null on error.")]
        ///
        /// # Safety
        /// A non-null data pointer must address len initialized pointers,
        /// each null or a live float handle.
        #[unsafe(no_mangle)]
        pub unsafe extern "C" fn $name(
            data: *const *const PurempFloat,
            len: usize,
            precision: u64,
        ) -> *mut PurempDistribution {
            catch_pointer(|| {
                let samples = unsafe { floats(data, len) }?;
                let law = $law::fit_mle(&samples, precision).ok()?;
                Some(Box::into_raw(Box::new(PurempDistribution(
                    Distribution::$law(law),
                ))))
            })
        }
    };
}

continuous_fit!(puremp_distribution_fit_normal, Normal);
continuous_fit!(puremp_distribution_fit_uniform, Uniform);
continuous_fit!(puremp_distribution_fit_exponential, Exponential);
continuous_fit!(puremp_distribution_fit_student_t, StudentT);
continuous_fit!(puremp_distribution_fit_chi_squared, ChiSquared);
continuous_fit!(puremp_distribution_fit_fisher_f, FisherF);
continuous_fit!(puremp_distribution_fit_gamma, Gamma);
continuous_fit!(puremp_distribution_fit_beta, Beta);
continuous_fit!(puremp_distribution_fit_weibull, Weibull);
continuous_fit!(puremp_distribution_fit_log_normal, LogNormal);
continuous_fit!(puremp_distribution_fit_cauchy, Cauchy);
continuous_fit!(puremp_distribution_fit_logistic, Logistic);
continuous_fit!(puremp_distribution_fit_pareto, Pareto);

operation! {
    /// Copies a parameter by zero-based position in the constructor.
    fn puremp_distribution_parameter(d:PurempDistribution; index:usize) -> PurempFloat {
        let (first, second) = match d {
            Distribution::Normal(v) => (v.mean(), Some(v.std_dev())),
            Distribution::Uniform(v) => (v.lower(), Some(v.upper())),
            Distribution::Exponential(v) => (v.rate(), None),
            Distribution::StudentT(v) => (v.df(), None),
            Distribution::ChiSquared(v) => (v.df(), None),
            Distribution::FisherF(v) => (v.df().0, Some(v.df().1)),
            Distribution::Gamma(v) => (v.shape(), Some(v.scale())),
            Distribution::Beta(v) => (v.alpha(), Some(v.beta())),
            Distribution::Weibull(v) => (v.shape(), Some(v.scale())),
            Distribution::LogNormal(v) => (v.mu(), Some(v.sigma())),
            Distribution::Cauchy(v) => (v.location(), Some(v.scale())),
            Distribution::Logistic(v) => (v.location(), Some(v.scale())),
            Distribution::Pareto(v) => (v.minimum(), Some(v.shape())),
        };
        match index {
            0 => Some(first.clone()),
            1 => second.cloned(),
            _ => None,
        }
    }
}

macro_rules! discrete_fit {
    ($name:ident, $law:ident, ($($arg:ident:$t:ty),*), |$xs:ident| $fit:expr) => {
        #[doc=concat!("Returns a fitted ",stringify!($law)," distribution or null on error.")]
        ///
        /// # Safety
        /// A non-null data pointer must address len initialized counts.
        /// Any non-null handle must be a live float.
        #[unsafe(no_mangle)]
        pub unsafe extern "C" fn $name(data:*const u64, len:usize, $($arg:$t),*) -> *mut PurempDiscrete {
            catch_pointer(|| {
                let $xs = unsafe { observations(data, len) }?;
                let law = $fit.ok()?;
                Some(Box::into_raw(Box::new(PurempDiscrete(Discrete::$law(law)))))
            })
        }
    }
}

discrete_fit!(puremp_discrete_fit_poisson, Poisson, (p:u64), |xs| Poisson::fit_mle(xs,p));
discrete_fit!(puremp_discrete_fit_geometric, Geometric, (p:u64), |xs| Geometric::fit_mle(xs,p));
discrete_fit!(puremp_discrete_fit_binomial, Binomial, (n:u64,p:u64), |xs| Binomial::fit_mle(n,xs,p));
discrete_fit!(puremp_discrete_fit_negative_binomial, NegativeBinomial, (shape:*const PurempFloat,p:u64), |xs| NegativeBinomial::fit_mle(unsafe { shape.as_ref() }?.0.clone(),xs,p));
discrete_fit!(puremp_discrete_fit_hypergeometric, Hypergeometric, (population:u64,draws:u64), |xs| Hypergeometric::fit_mle(population,draws,xs));

operation! {
    /// Copies a parameter by zero-based position in the C constructor.
    /// Integer counts are represented exactly at 64 bits.
    fn puremp_discrete_parameter(d:PurempDiscrete; index:usize) -> PurempFloat {
        let count = |k| Float::from_int(&Int::from_u64(k), 64, RoundingMode::Nearest);
        Some(match (d,index) {
            (Discrete::Binomial(v),0) => v.probability().clone(),
            (Discrete::Binomial(v),1) => count(v.trials()),
            (Discrete::Poisson(v),0) => v.rate().clone(),
            (Discrete::NegativeBinomial(v),0) => v.shape().clone(),
            (Discrete::NegativeBinomial(v),1) => v.probability().clone(),
            (Discrete::Geometric(v),0) => v.probability().clone(),
            (Discrete::Hypergeometric(v),0) => count(v.population()),
            (Discrete::Hypergeometric(v),1) => count(v.successes()),
            (Discrete::Hypergeometric(v),2) => count(v.draws()),
            _ => return None,
        })
    }
}

/// Joint distribution of category counts with exact normalized weights.
pub struct PurempMultinomial(pub(super) Multinomial);

/// Releases an owned multinomial. Null is ignored.
///
/// # Safety
/// A non-null handle must be live and must not be reused.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn puremp_multinomial_free(d: *mut PurempMultinomial) {
    if !d.is_null() {
        drop(unsafe { Box::from_raw(d) });
    }
}

macro_rules! multinomial_new {
    ($name:ident, $doc:literal, |$n:ident, $values:ident| $law:expr) => {
        #[doc=$doc]
        ///
        /// # Safety
        /// A non-null data pointer must address len initialized pointers,
        /// each null or a live float handle.
        #[unsafe(no_mangle)]
        pub unsafe extern "C" fn $name(
            $n: u64,
            data: *const *const PurempFloat,
            len: usize,
        ) -> *mut PurempMultinomial {
            catch_pointer(|| {
                let $values = unsafe { floats(data, len) }?;
                let law = $law.ok()?;
                Some(Box::into_raw(Box::new(PurempMultinomial(law))))
            })
        }
    };
}
multinomial_new!(
    puremp_multinomial_new,
    "Constructs a multinomial from nonnegative probabilities summing to one.",
    |n, values| Multinomial::new(n, values)
);
multinomial_new!(
    puremp_multinomial_from_weights,
    "Constructs a multinomial by normalizing nonnegative weights.",
    |n, values| Multinomial::from_weights(n, &values)
);

/// Estimates exact category proportions from one count vector.
///
/// # Safety
/// A non-null data pointer must address len initialized counts.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn puremp_multinomial_fit(
    data: *const u64,
    len: usize,
) -> *mut PurempMultinomial {
    catch_pointer(|| {
        let law = Multinomial::fit_mle(unsafe { observations(data, len) }?).ok()?;
        Some(Box::into_raw(Box::new(PurempMultinomial(law))))
    })
}

operation! {
    /// Probability of a zero-based category, rounded to nearest.
    fn puremp_multinomial_probability(d:PurempMultinomial; index:usize, precision:u64) -> PurempFloat {
        d.probability(index, precision).ok()
    }
}

macro_rules! multinomial_eval {
    ($name:ident, $method:ident) => {
        #[doc=concat!("Evaluates ", stringify!($method), " on one count vector.")]
        ///
        /// # Safety
        /// A non-null data pointer must address len initialized counts.
        /// The law must be null or a live multinomial handle.
        #[unsafe(no_mangle)]
        pub unsafe extern "C" fn $name(
            d: *const PurempMultinomial,
            data: *const u64,
            len: usize,
            precision: u64,
            rounding: c_int,
        ) -> *mut PurempFloat {
            catch_pointer(|| {
                if !(0..=4).contains(&rounding) {
                    return None;
                }
                let law = &unsafe { d.as_ref() }?.0;
                let counts = unsafe { observations(data, len) }?;
                let result = law
                    .$method(counts, precision, rounding_from_c(rounding))
                    .ok()?;
                Some(Box::into_raw(Box::new(PurempFloat(result))))
            })
        }
    };
}
multinomial_eval!(puremp_multinomial_pmf, checked_pmf);
multinomial_eval!(puremp_multinomial_logpmf, checked_logpmf);
