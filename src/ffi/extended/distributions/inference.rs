//! Reproducible draws and statistical summaries for C callers.
use super::*;
use crate::{
    SeedRng,
    stats::{self, ConfidenceInterval, LinearRegression, StreamingCovariance, StreamingStats},
};
use std::sync::Mutex;

macro_rules! handle {
    ($name:ident,$inner:ty,$free:ident,$description:literal) => {
        #[doc=$description]
        pub struct $name($inner);
        /// Releases the returned handle. Null is ignored.
        ///
        /// # Safety
        /// A non-null handle must be live, owned and never reused after this call.
        #[unsafe(no_mangle)]
        pub unsafe extern "C" fn $free(p: *mut $name) {
            if !p.is_null() {
                drop(unsafe { Box::from_raw(p) });
            }
        }
    };
}
handle!(
    PurempSeedRng,
    Mutex<SeedRng>,
    puremp_rng_free,
    "A reproducible random stream. Draws on one handle are serialized."
);
handle!(
    PurempConfidence,
    ConfidenceInterval,
    puremp_confidence_free,
    "Lower and upper confidence limits."
);
handle!(
    PurempRegression,
    LinearRegression,
    puremp_regression_free,
    "Fitted slope, intercept, R² and residual sum of squares."
);
handle!(
    PurempStream,
    StreamingStats,
    puremp_stream_free,
    "Immutable single-variable summary."
);
handle!(
    PurempPairStream,
    StreamingCovariance,
    puremp_pair_stream_free,
    "Immutable paired summary."
);

mod order;
pub use order::*;

/// Creates a deterministic SplitMix64 stream for simulation.
#[unsafe(no_mangle)]
pub extern "C" fn puremp_rng_new(seed: u64) -> *mut PurempSeedRng {
    catch_pointer(|| {
        Some(Box::into_raw(Box::new(PurempSeedRng(Mutex::new(
            SeedRng::new(seed),
        )))))
    })
}
operation! {
    /// Copies the stream at its current position.
    fn puremp_rng_clone(rng:PurempSeedRng)->PurempSeedRng {
        Some(Mutex::new(rng.lock().ok()?.clone()))
    }
}
operation! {
    /// Advances the RNG and returns one draw.
    fn puremp_distribution_sample(d:PurempDistribution,rng:PurempSeedRng;precision:u64)->PurempFloat {
        dispatch!(d,sample,precision,&mut *rng.lock().ok()?)
    }
}
operation! {
    /// Advances the RNG and returns one count.
    fn puremp_discrete_sample(d:PurempDiscrete,rng:PurempSeedRng;precision:u64)->PurempInt{
        count_law!(d,sample,precision,&mut *rng.lock().ok()?).map(Int::from_u64)
    }
}

/// Draws category counts. Returns one on success and zero on failure.
/// The output must have exactly one slot per category. Failure leaves it unchanged.
///
/// # Safety
/// Handles must be live or null. A non-null output must point to len
/// writable u64 slots which do not alias either handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn puremp_multinomial_sample(
    d: *const PurempMultinomial,
    rng: *const PurempSeedRng,
    precision: u64,
    out: *mut u64,
    len: usize,
) -> c_int {
    let draw = catch_unwind(AssertUnwindSafe(|| {
        let law = &unsafe { d.as_ref() }?.0;
        if out.is_null() || len != law.categories() {
            return None;
        }
        let mut rng = unsafe { rng.as_ref() }?.0.lock().ok()?;
        let values = law.sample(precision, &mut *rng).ok()?;
        unsafe {
            ptr::copy_nonoverlapping(values.as_ptr(), out, len);
        }
        Some(1)
    }));
    draw.ok().flatten().unwrap_or(0)
}

/// Percentile bootstrap limits for a sample mean. A thread count of one
/// runs serially. Zero chooses the default. Explicit counts above one
/// require the parallel feature.
///
/// # Safety
/// Handles and data may be null. Otherwise the handles must be live,
/// and data must refer to len initialized float handle pointers each
/// of which is null or live.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn puremp_bootstrap_mean_interval(
    data: *const *const PurempFloat,
    len: usize,
    confidence: *const PurempFloat,
    resamples: usize,
    precision: u64,
    rng: *const PurempSeedRng,
    threads: usize,
) -> *mut PurempConfidence {
    catch_pointer(|| {
        let observations = unsafe { fit::floats(data, len) }?;
        let level = &unsafe { confidence.as_ref() }?.0;
        let mut rng = unsafe { rng.as_ref() }?.0.lock().ok()?;
        let result = if threads == 1 || (!cfg!(feature = "parallel") && threads == 0) {
            stats::bootstrap_mean_interval(&observations, level, resamples, precision, &mut *rng)
        } else {
            #[cfg(feature = "parallel")]
            {
                crate::parallel::with_threads(threads, || {
                    stats::bootstrap_mean_interval_parallel(
                        &observations,
                        level,
                        resamples,
                        precision,
                        &mut *rng,
                    )
                })
            }
            #[cfg(not(feature = "parallel"))]
            {
                return None;
            }
        };
        Some(Box::into_raw(Box::new(PurempConfidence(result.ok()?))))
    })
}

/// A least squares line fit to paired observations.
///
/// # Safety
/// Each non-null array must refer to len initialized float handle pointers
/// each of which is null or live.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn puremp_regression_fit(
    xs: *const *const PurempFloat,
    ys: *const *const PurempFloat,
    len: usize,
    precision: u64,
) -> *mut PurempRegression {
    catch_pointer(|| {
        let xs = unsafe { fit::floats(xs, len) }?;
        let ys = unsafe { fit::floats(ys, len) }?;
        let fit = stats::linear_regression(&xs, &ys, precision).ok()?;
        Some(Box::into_raw(Box::new(PurempRegression(fit))))
    })
}

macro_rules! field {
    ($name:ident,$handle:ident,$field:ident) => {
        operation! {
            #[doc=concat!("Copies the ",stringify!($field)," field.")]
            fn $name(h:$handle)->PurempFloat{Some(h.$field.clone())}
        }
    };
}
field!(puremp_confidence_lower, PurempConfidence, lower);
field!(puremp_confidence_upper, PurempConfidence, upper);
field!(puremp_regression_slope, PurempRegression, slope);
field!(puremp_regression_intercept, PurempRegression, intercept);
field!(puremp_regression_r_squared, PurempRegression, r_squared);
field!(
    puremp_regression_residual_sum_squares,
    PurempRegression,
    residual_sum_squares
);
operation! {
    /// Predicts y from x with one final rounding.
    fn puremp_regression_predict(h:PurempRegression,x:PurempFloat;precision:u64)->PurempFloat{h.predict(x,precision).ok()}
}

macro_rules! stream {
    ($name:ident,$model:ident,$new:ident,$count:ident,$push:ident,$merge:ident,($($x:ident),+),$($query:ident => $method:ident),+) => {
        /// Starts an empty immutable summary.
        #[unsafe(no_mangle)]
        pub extern "C" fn $new(precision:u64)->*mut $name {
            catch_pointer(||Some(Box::into_raw(Box::new($name($model::new(precision).ok()?)))))
        }
        /// Number of observations. Returns zero for a null handle.
        ///
        /// # Safety
        /// The handle must be live or null.
        #[unsafe(no_mangle)]
        pub unsafe extern "C" fn $count(h:*const $name)->u64 {
            unsafe{h.as_ref()}.map_or(0,|h|h.0.count())
        }
        operation!{
            /// Returns a new summary with an additional observation.
            fn $push(h:$name,$($x:PurempFloat),+)->$name{
                let mut result=h.clone();
                result.push($($x),+).ok()?;
                Some(result)
            }
        }
        operation!{
            /// Returns a new summary of the combined data.
            fn $merge(h:$name,other:$name)->$name{
                let mut result=h.clone();
                result.merge(other).ok()?;
                Some(result)
            }
        }
        $(operation!{
            #[doc=concat!("Returns ",stringify!($method)," from the summary.")]
            fn $query(h:$name)->PurempFloat{h.$method().ok()}
        })+
    }
}
stream!(PurempStream,StreamingStats,puremp_stream_new,puremp_stream_count,puremp_stream_push,puremp_stream_merge,(x),
    puremp_stream_mean=>mean,puremp_stream_variance=>variance,puremp_stream_sample_variance=>sample_variance,
    puremp_stream_std_dev=>std_dev,puremp_stream_sample_std_dev=>sample_std_dev);
stream!(PurempPairStream,StreamingCovariance,puremp_pair_stream_new,puremp_pair_stream_count,puremp_pair_stream_push,puremp_pair_stream_merge,(x,y),
    puremp_pair_stream_covariance=>covariance,puremp_pair_stream_sample_covariance=>sample_covariance,puremp_pair_stream_correlation=>correlation);
operation! {
    /// The smallest observation, or null for an empty stream.
    fn puremp_stream_min(h:PurempStream)->PurempFloat{h.min().cloned()}
}
operation! {
    /// The largest observation, or null for an empty stream.
    fn puremp_stream_max(h:PurempStream)->PurempFloat{h.max().cloned()}
}
operation! {
    /// Copies the first marginal summary.
    fn puremp_pair_stream_x(h:PurempPairStream)->PurempStream{Some(h.x().clone())}
}
operation! {
    /// Copies the second marginal summary.
    fn puremp_pair_stream_y(h:PurempPairStream)->PurempStream{Some(h.y().clone())}
}
