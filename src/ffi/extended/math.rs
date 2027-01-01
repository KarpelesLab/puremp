//! Scalar numerical functions with explicit precision.
use super::*;
use crate::float::Average;

macro_rules! rounded {
    ($name:ident, $method:ident $(, $arg:ident)*) => {
        operation! {
            #[doc=concat!("Finite-input version of [`Float::", stringify!($method), "`].")]
            fn $name(a: PurempFloat $(,$arg: PurempFloat)*; precision:u64, rounding:c_int) -> PurempFloat {
                if precision == 0 || precision >= 1<<30 || !(0..=4).contains(&rounding) { return None; }
                a.$method($($arg,)* precision, rounding_from_c(rounding)).ok()
            }
        }
    };
}

macro_rules! nearest {
    ($name:ident, $method:ident $(, $arg:ident)*) => {
        operation! {
            #[doc=concat!("Nearest-mode numerical evaluation via [`Float::", stringify!($method), "`].")]
            fn $name(a: PurempFloat $(,$arg: PurempFloat)*; precision:u64) -> PurempFloat {
                a.$method($($arg,)* precision).ok()
            }
        }
    };
}

macro_rules! ordered {
    ($name:ident, $method:ident, $order:ty $(, $arg:ident:$ty:ty)*) => {
        operation! {
            #[doc=concat!("Finite-input version of [`Float::", stringify!($method), "`].")]
            fn $name(a: PurempFloat; order:$order, $($arg:$ty,)* precision:u64, rounding:c_int) -> PurempFloat {
                if precision == 0 || precision >= 1<<30 || !(0..=4).contains(&rounding) { return None; }
                a.$method(order, $($arg,)* precision, rounding_from_c(rounding)).ok()
            }
        }
    };
}

rounded!(puremp_float_checked_round, checked_round);
rounded!(puremp_float_checked_sqrt, checked_sqrt);
rounded!(puremp_float_checked_ln, checked_ln);
rounded!(puremp_float_checked_exp, checked_exp);
rounded!(puremp_float_checked_sin, checked_sin);
rounded!(puremp_float_checked_cos, checked_cos);
rounded!(puremp_float_checked_tan, checked_tan);
rounded!(puremp_float_cbrt, checked_cbrt);
rounded!(puremp_float_recip_sqrt, checked_recip_sqrt);
rounded!(puremp_float_log10, checked_log10);
rounded!(puremp_float_exp10, checked_exp10);
rounded!(puremp_float_checked_add, checked_add, b);
rounded!(puremp_float_checked_sub, checked_sub, b);
rounded!(puremp_float_checked_mul, checked_mul, b);
rounded!(puremp_float_checked_div, checked_div, b);
rounded!(puremp_float_agm, checked_agm, b);
ordered!(puremp_float_rootn, checked_rootn, u32);
ordered!(puremp_float_powi, checked_powi, i64);
ordered!(puremp_float_pow_ratio, checked_pow_ratio, i64, d: u32);

rounded!(puremp_float_log1mexp, checked_log1mexp);
rounded!(puremp_float_erfcx, checked_erfcx);
rounded!(puremp_float_atanpi, checked_atanpi);
rounded!(puremp_float_acospi, checked_acospi);
rounded!(puremp_float_asinpi, checked_asinpi);
rounded!(puremp_float_tanpi, checked_tanpi);
rounded!(puremp_float_dawson, checked_dawson);
rounded!(puremp_float_erfi, checked_erfi);
rounded!(puremp_float_logaddexp, checked_logaddexp, arg0);
rounded!(puremp_float_logsubexp, checked_logsubexp, arg0);
rounded!(puremp_float_remainder, checked_remainder, arg0);
rounded!(puremp_float_fmod, checked_fmod, arg0);
rounded!(puremp_float_atan2pi, checked_atan2pi, arg0);
rounded!(
    puremp_float_hypergeometric_0f1,
    checked_hypergeometric_0f1,
    arg0
);
rounded!(
    puremp_float_hypergeometric_1f1,
    checked_hypergeometric_1f1,
    arg0,
    arg1
);
rounded!(
    puremp_float_hypergeometric_2f1,
    checked_hypergeometric_2f1,
    arg0,
    arg1,
    arg2
);
ordered!(puremp_float_legendre, checked_legendre, u32);
ordered!(puremp_float_laguerre, checked_laguerre, u32);
ordered!(puremp_float_hermite, checked_hermite, u32);
ordered!(puremp_float_chebyshev_t, checked_chebyshev_t, u32);
ordered!(puremp_float_chebyshev_u, checked_chebyshev_u, u32);

/// Generalized hypergeometric function with argument `x`. Empty parameter
/// lists may use null pointers. Lists have a maximum of 64 entries each.
///
/// # Safety
/// Each non-null array must contain the specified number of readable
/// pointers. Every non-null float handle must be live throughout this call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn puremp_float_hypergeometric_pfq(
    x: *const PurempFloat,
    upper: *const *const PurempFloat,
    n_upper: usize,
    lower: *const *const PurempFloat,
    n_lower: usize,
    precision: u64,
    rounding: c_int,
) -> *mut PurempFloat {
    use crate::special::hyper::{MAX_PARAMETERS, hyper};
    catch_pointer(|| {
        if n_upper.max(n_lower) > MAX_PARAMETERS
            || precision == 0
            || precision >= 1 << 30
            || !(0..=4).contains(&rounding)
        {
            return None;
        }
        // SAFETY: All borrowed handles stay within the call.
        let x = &unsafe { x.as_ref() }?.0;
        let a = unsafe { float_refs(upper, n_upper) }?;
        let b = unsafe { float_refs(lower, n_lower) }?;
        let result = hyper(x, &a, &b, precision, rounding_from_c(rounding)).ok()?;
        Some(flt_handle(result))
    })
}

operation! {
    /// Multiply a finite number by two raised to a signed integer power.
    fn puremp_float_ldexp(a:PurempFloat,shift:PurempInt) -> PurempFloat {
        a.checked_ldexp(shift.to_i128()?).ok()
    }
}

/// Return a normalized fraction and write the owned exponent on success.
///
/// # Safety
/// A non-null input must be a live float. The output must be null or a
/// writable location for a new handle, disjoint from the input.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn puremp_float_frexp(
    a: *const PurempFloat,
    exponent: *mut *mut PurempInt,
) -> *mut PurempFloat {
    catch_pointer(|| {
        if exponent.is_null() {
            return None;
        }
        let (fraction, e) = unsafe { a.as_ref() }?.0.frexp();
        let n = Int::from_i128(e);
        let result = flt_handle(fraction);
        unsafe { exponent.write(to_handle(n)) };
        Some(result)
    })
}

macro_rules! rounded_pair {
    ($name:ident, $method:ident, $description:literal $(, $other:ident)*) => {
        #[doc=$description]
        ///
        /// # Safety
        /// Non-null inputs must be live floats. The output must be null or a
        /// writable location for a new handle, disjoint from the inputs.
        #[unsafe(no_mangle)]
        pub unsafe extern "C" fn $name(
            a: *const PurempFloat,
            $($other: *const PurempFloat,)*
            p: u64,
            rounding: c_int,
            second: *mut *mut PurempFloat,
        ) -> *mut PurempFloat {
            catch_pointer(|| {
                if second.is_null() {
                    return None;
                }
                let (s, c) = unsafe { a.as_ref() }?
                    .0
                    .$method($(&unsafe { $other.as_ref() }?.0,)* p, checked_mode(p, rounding)?)
                    .ok()?;
                let result = flt_handle(s);
                unsafe { second.write(flt_handle(c)) };
                Some(result)
            })
        }
    };
}

rounded_pair!(
    puremp_float_add_sub,
    checked_add_sub,
    "Return the sum and write the owned difference on success.",
    b
);
rounded_pair!(
    puremp_float_sin_cospi,
    checked_sin_cospi,
    "Return the sine of πa and write the owned cosine on success."
);
rounded_pair!(
    puremp_float_sinh_cosh,
    checked_sinh_cosh,
    "Return the hyperbolic sine and write the owned hyperbolic cosine on success."
);
rounded_pair!(
    puremp_float_si_ci,
    checked_si_ci,
    "For positive x return Si(x) and write the owned Ci(x) on success."
);
rounded_pair!(
    puremp_float_shi_chi,
    checked_shi_chi,
    "For positive x return Shi(x) and write the owned Chi(x) on success."
);

/// Return the remainder and write the signed low 31 quotient bits on success.
///
/// # Safety
/// Non-null inputs must be live floats. The output must be null or a
/// writable i32 location disjoint from both inputs.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn puremp_float_remquo(
    a: *const PurempFloat,
    b: *const PurempFloat,
    p: u64,
    rounding: c_int,
    quotient: *mut i32,
) -> *mut PurempFloat {
    catch_pointer(|| {
        if quotient.is_null() || p == 0 || p >= 1 << 30 || !(0..=4).contains(&rounding) {
            return None;
        }
        let b = &unsafe { b.as_ref() }?.0;
        let (r, q) = unsafe { a.as_ref() }?
            .0
            .checked_remquo(b, p, rounding_from_c(rounding))
            .ok()?;
        let result = flt_handle(r);
        unsafe { quotient.write(q) };
        Some(result)
    })
}

/// Maximum available threads per operation. A serial build returns one.
#[unsafe(no_mangle)]
pub extern "C" fn puremp_parallel_threads() -> usize {
    #[cfg(feature = "parallel")]
    {
        crate::parallel::threads()
    }
    #[cfg(not(feature = "parallel"))]
    {
        1
    }
}

enum Reduction {
    Sum,
    Dot(*const *const PurempFloat),
    Norm,
    Average(Average),
    LogSumExp,
}

// Safety: a non-null array holds len readable pointers, each null or a
// live handle for 'a. The array itself need only be live during this call.
unsafe fn float_refs<'a>(
    ptr: *const *const PurempFloat,
    len: usize,
) -> Option<alloc::vec::Vec<&'a Float>> {
    unsafe { handle_refs(ptr, len, |x| &x.0) }
}

// Safety: each non-null array holds len readable pointers, each null or a
// live handle for the duration of the call. References stay in this scope.
unsafe fn reduce_handles(
    xs: *const *const PurempFloat,
    op: Reduction,
    len: usize,
    p: u64,
    rounding: c_int,
    threads: usize,
) -> *mut PurempFloat {
    catch_pointer(|| {
        if p == 0 || p >= 1 << 30 || !(0..=4).contains(&rounding) {
            return None;
        }
        let mode = rounding_from_c(rounding);
        let x = unsafe { float_refs(xs, len) }?;
        let y = match op {
            Reduction::Dot(ptr) => Some(unsafe { float_refs(ptr, len) }?),
            _ => None,
        };
        // Keep the owners in C. Only shared references enter the workers.
        #[cfg(feature = "parallel")]
        if threads != 1 {
            return crate::parallel::with_threads(threads, || {
                let value = match op {
                    Reduction::Average(kind) => kind.reduce::<true>(&x, p, mode),
                    Reduction::LogSumExp => crate::float::log_sum::<true>(&x, p, mode),
                    _ => Float::parallel_reduce(
                        &x,
                        y.as_deref(),
                        p,
                        mode,
                        matches!(op, Reduction::Norm),
                    ),
                };
                value.ok().map(flt_handle)
            });
        }
        #[cfg(not(feature = "parallel"))]
        if threads > 1 {
            return None;
        }
        let value = match op {
            Reduction::Average(kind) => kind.reduce::<false>(&x, p, mode).ok()?,
            Reduction::Norm => Float::finite_norm(&x, p, mode).ok()?.0,
            Reduction::LogSumExp => crate::float::log_sum::<false>(&x, p, mode).ok()?,
            _ => Float::reduce(&x, y.as_deref(), p, mode, true).ok()?.0,
        };
        Some(flt_handle(value))
    })
}

/// Sums finite values with one rounding. An empty array yields +0.
///
/// # Safety
/// A non-null array must contain `len` pointers, each null or a live float.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn puremp_float_sum(
    xs: *const *const PurempFloat,
    len: usize,
    precision: u64,
    rounding: c_int,
) -> *mut PurempFloat {
    // SAFETY: The array contract is inherited from this entry point.
    unsafe { reduce_handles(xs, Reduction::Sum, len, precision, rounding, 1) }
}

/// Dot product of finite values with one rounding. Empty arrays yield +0.
///
/// # Safety
/// Each non-null array must contain `len` pointers, each null or a live float.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn puremp_float_dot(
    xs: *const *const PurempFloat,
    ys: *const *const PurempFloat,
    len: usize,
    precision: u64,
    rounding: c_int,
) -> *mut PurempFloat {
    // SAFETY: The array contracts are inherited from this entry point.
    unsafe { reduce_handles(xs, Reduction::Dot(ys), len, precision, rounding, 1) }
}

/// Weighted sum with the same contract as [`puremp_float_dot`].
///
/// # Safety
/// Each non-null array must contain `len` pointers, each null or a live float.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn puremp_float_weighted_sum(
    xs: *const *const PurempFloat,
    weights: *const *const PurempFloat,
    len: usize,
    p: u64,
    rounding: c_int,
) -> *mut PurempFloat {
    unsafe { reduce_handles(xs, Reduction::Dot(weights), len, p, rounding, 1) }
}

/// Euclidean norm with one rounding. An empty array yields +0.
///
/// # Safety
/// A non-null array must contain `len` pointers, each null or a live float.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn puremp_float_norm(
    xs: *const *const PurempFloat,
    len: usize,
    p: u64,
    rounding: c_int,
) -> *mut PurempFloat {
    unsafe { reduce_handles(xs, Reduction::Norm, len, p, rounding, 1) }
}

/// Natural log of a sum of exponentials for a nonempty array.
///
/// # Safety
/// A non-null array must contain `len` pointers, each null or a live float.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn puremp_float_logsumexp(
    xs: *const *const PurempFloat,
    len: usize,
    p: u64,
    rounding: c_int,
) -> *mut PurempFloat {
    unsafe { reduce_handles(xs, Reduction::LogSumExp, len, p, rounding, 1) }
}

/// Return the sign of Σ wᵢ exp(xᵢ) and write an owned log magnitude.
/// Exact cancellation writes a null pointer. Errors return −2 and leave
/// the output location unchanged.
///
/// # Safety
/// Each non-null array must contain `len` pointers to null or live floats.
/// A non-null `log_abs` must be writable and disjoint from the inputs.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn puremp_float_signed_logsumexp(
    xs: *const *const PurempFloat,
    weights: *const *const PurempFloat,
    len: usize,
    p: u64,
    rounding: c_int,
    log_abs: *mut *mut PurempFloat,
) -> c_int {
    unsafe { puremp_float_signed_logsumexp_parallel(xs, weights, len, p, rounding, 1, log_abs) }
}

/// As [`puremp_float_signed_logsumexp`] with a per-call worker limit.
/// Zero selects automatic scheduling.
///
/// # Safety
/// Both arrays and the output follow [`puremp_float_signed_logsumexp`].
/// Inputs must remain immutable for this synchronous call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn puremp_float_signed_logsumexp_parallel(
    xs: *const *const PurempFloat,
    weights: *const *const PurempFloat,
    len: usize,
    p: u64,
    rounding: c_int,
    threads: usize,
    log_abs: *mut *mut PurempFloat,
) -> c_int {
    catch_unwind(AssertUnwindSafe(|| {
        let out = unsafe { log_abs.as_mut() }?;
        let mode = checked_mode(p, rounding)?;
        let x = unsafe { float_refs(xs, len) }?;
        let b = unsafe { float_refs(weights, len) }?;
        #[cfg(feature = "parallel")]
        let value = crate::parallel::with_threads(threads, || {
            crate::float::signed_log_sum::<true>(&x, &b, p, mode)
        })
        .ok()?;
        #[cfg(not(feature = "parallel"))]
        let value = {
            if threads > 1 {
                return None;
            }
            crate::float::signed_log_sum::<false>(&x, &b, p, mode).ok()?
        };
        let (v, sign) = match value {
            Some((log, sign)) => (flt_handle(log), c_int::from(sign)),
            None => (ptr::null_mut(), 0),
        };
        *out = v;
        Some(sign)
    }))
    .ok()
    .flatten()
    .unwrap_or(-2)
}

macro_rules! threaded_reduction {
    ($name:ident, $op:expr $(, $y:ident)?) => {
        /// Finite reduction with a per-call thread limit. Zero selects
        /// the available parallelism. One always uses the serial path.
        /// Returns null on invalid input or an unsupported thread request.
        ///
        /// # Safety
        /// Each non-null array must hold `len` null or live float pointers
        /// that remain valid and immutable until the function returns.
        #[unsafe(no_mangle)]
        pub unsafe extern "C" fn $name(
            xs: *const *const PurempFloat,
            $($y: *const *const PurempFloat,)?
            len: usize, p: u64, rounding: c_int, threads: usize,
        ) -> *mut PurempFloat {
            unsafe { reduce_handles(xs, $op, len, p, rounding, threads) }
        }
    };
}
macro_rules! average_reduction {
    ($name:ident, $parallel:ident, $kind:ident, $method:ident) => {
        #[doc=concat!("Single-rounding reduction via [`Float::",stringify!($method),"`].")]
        ///
        /// # Safety
        /// A non-null array must contain `len` pointers, each null or a live float.
        #[unsafe(no_mangle)]
        pub unsafe extern "C" fn $name(
            xs: *const *const PurempFloat,
            len: usize,
            p: u64,
            rounding: c_int,
        ) -> *mut PurempFloat {
            unsafe { reduce_handles(xs, Reduction::Average(Average::$kind), len, p, rounding, 1) }
        }
        threaded_reduction!($parallel, Reduction::Average(Average::$kind));
    };
}
average_reduction!(
    puremp_float_mean,
    puremp_float_mean_parallel,
    Mean,
    checked_mean
);
average_reduction!(
    puremp_float_mean_square,
    puremp_float_mean_square_parallel,
    MeanSquare,
    checked_mean_square
);
average_reduction!(
    puremp_float_root_mean_square,
    puremp_float_root_mean_square_parallel,
    RootMeanSquare,
    checked_root_mean_square
);
threaded_reduction!(puremp_float_sum_parallel, Reduction::Sum);
threaded_reduction!(puremp_float_dot_parallel, Reduction::Dot(ys), ys);
threaded_reduction!(
    puremp_float_weighted_sum_parallel,
    Reduction::Dot(weights),
    weights
);
threaded_reduction!(puremp_float_norm_parallel, Reduction::Norm);
threaded_reduction!(puremp_float_logsumexp_parallel, Reduction::LogSumExp);

rounded!(puremp_float_exp2, checked_exp2);
rounded!(puremp_float_expm1, checked_expm1);
rounded!(puremp_float_exp2m1, checked_exp2m1);
rounded!(puremp_float_exp10m1, checked_exp10m1);
rounded!(puremp_float_log2, checked_log2);
rounded!(puremp_float_log1p, checked_log1p);
rounded!(puremp_float_log2p1, checked_log2p1);
rounded!(puremp_float_log10p1, checked_log10p1);
rounded!(puremp_float_exprel, checked_exprel);
rounded!(puremp_float_expm1mx, checked_expm1mx);
rounded!(puremp_float_log1pmx, checked_log1pmx);
rounded!(puremp_float_cosm1, checked_cosm1);
rounded!(puremp_float_cospi_m1, checked_cospi_m1);
rounded!(puremp_float_sigmoid, checked_sigmoid);
rounded!(puremp_float_sigmoid_derivative, checked_sigmoid_derivative);
rounded!(puremp_float_silu, checked_silu);
rounded!(puremp_float_silu_derivative, checked_silu_derivative);
rounded!(puremp_float_gelu, checked_gelu);
rounded!(puremp_float_gelu_derivative, checked_gelu_derivative);
rounded!(
    puremp_float_binary_cross_entropy_with_logits,
    checked_binary_cross_entropy_with_logits,
    target
);
rounded!(puremp_float_softplus, checked_softplus);
rounded!(puremp_float_log_sigmoid, checked_log_sigmoid);
rounded!(puremp_float_logit, checked_logit);
rounded!(puremp_float_sinpi, checked_sinpi);
rounded!(puremp_float_sinc, checked_sinc);
rounded!(puremp_float_sincpi, checked_sincpi);
rounded!(puremp_float_cospi, checked_cospi);
rounded!(puremp_float_asin, checked_asin);
rounded!(puremp_float_acos, checked_acos);
rounded!(puremp_float_atan, checked_atan);
rounded!(puremp_float_coshm1, checked_coshm1);
rounded!(puremp_float_sinhc, checked_sinhc);
rounded!(puremp_float_tanhc, checked_tanhc);
rounded!(puremp_float_asinhc, checked_asinhc);
rounded!(puremp_float_sinh, checked_sinh);
rounded!(puremp_float_cosh, checked_cosh);
rounded!(puremp_float_tanh, checked_tanh);
rounded!(puremp_float_asinh, checked_asinh);
rounded!(puremp_float_acosh, checked_acosh);
rounded!(puremp_float_atanh, checked_atanh);
rounded!(puremp_float_erf, checked_erf);
rounded!(puremp_float_erfc, checked_erfc);
rounded!(puremp_float_hypot, checked_hypot, b);
rounded!(puremp_float_atan2, checked_atan2, b);
rounded!(puremp_float_pow, checked_pow, b);
rounded!(puremp_float_fma, checked_fma, b, c);
rounded!(puremp_float_lerp, checked_lerp, b, t);
rounded!(puremp_float_midpoint, checked_midpoint, b);
rounded!(puremp_float_sqrt_ratio, checked_sqrt_ratio, b);
operation! {
    /// Square root rounded directly from an exact rational.
    fn puremp_float_sqrt_rational(x:PurempRat; precision:u64,rounding:c_int)->PurempFloat {
        if precision == 0 || precision >= 1<<30 || !(0..=4).contains(&rounding) { return None; }
        Float::checked_sqrt_rational(x,precision,rounding_from_c(rounding)).ok()
    }
}

rounded!(puremp_float_gamma_p_inv, checked_gamma_p_inv, q);
rounded!(puremp_float_gamma_q_inv, checked_gamma_q_inv, q);
rounded!(
    puremp_float_regularized_beta_inv,
    checked_regularized_beta_inv,
    b,
    q
);
rounded!(
    puremp_float_regularized_beta_complement_inv,
    checked_regularized_beta_complement_inv,
    b,
    q
);
rounded!(puremp_float_lambert_w, checked_lambert_w);
rounded!(puremp_float_lambert_wm1, checked_lambert_wm1);
rounded!(puremp_float_ei, checked_ei);
rounded!(puremp_float_e1, checked_e1);
rounded!(puremp_float_si, checked_si);
rounded!(puremp_float_ci, checked_ci);
rounded!(puremp_float_cin, checked_cin);
rounded!(puremp_float_shi, checked_shi);
rounded!(puremp_float_chi, checked_chi);
rounded!(puremp_float_fresnel_c, checked_fresnel_c);
rounded!(puremp_float_fresnel_s, checked_fresnel_s);
rounded!(puremp_float_elliptic_k, checked_elliptic_k);
rounded!(puremp_float_elliptic_e, checked_elliptic_e);
rounded!(puremp_float_elliptic_pi, checked_elliptic_pi, n);
rounded!(puremp_float_elliptic_f, checked_elliptic_f, phi);
rounded!(
    puremp_float_incomplete_elliptic_e,
    checked_incomplete_elliptic_e,
    phi
);
rounded!(
    puremp_float_incomplete_elliptic_pi,
    checked_incomplete_elliptic_pi,
    n,
    phi
);
rounded!(puremp_float_jacobi_sn, checked_jacobi_sn, u);
rounded!(puremp_float_jacobi_cn, checked_jacobi_cn, u);
rounded!(puremp_float_jacobi_dn, checked_jacobi_dn, u);

rounded!(puremp_float_riemann_zeta, checked_riemann_zeta);
rounded!(puremp_float_digamma, checked_digamma);
rounded!(puremp_float_airy_ai, checked_airy_ai);
rounded!(puremp_float_airy_bi, checked_airy_bi);
rounded!(puremp_float_hurwitz_zeta, checked_hurwitz_zeta, a2);
ordered!(puremp_float_bessel_j, checked_bessel_j, i64);
ordered!(puremp_float_bessel_i, checked_bessel_i, i64);
ordered!(puremp_float_bessel_y, checked_bessel_y, i64);
ordered!(puremp_float_bessel_k, checked_bessel_k, i64);
ordered!(
    puremp_float_spherical_bessel_j,
    checked_spherical_bessel_j,
    u32
);
ordered!(
    puremp_float_spherical_bessel_y,
    checked_spherical_bessel_y,
    u32
);
ordered!(
    puremp_float_spherical_bessel_i,
    checked_spherical_bessel_i,
    u32
);
ordered!(
    puremp_float_spherical_bessel_k,
    checked_spherical_bessel_k,
    u32
);
ordered!(puremp_float_struve_h, checked_struve_h, i64);
ordered!(puremp_float_struve_l, checked_struve_l, i64);
ordered!(puremp_float_polygamma, checked_polygamma, u64);
ordered!(puremp_float_polylog, checked_polylog, i64);
rounded!(puremp_float_erf_inv_rounded, checked_erf_inv);
rounded!(puremp_float_erfc_inv_rounded, checked_erfc_inv);
rounded!(puremp_float_gamma_p_rounded, checked_gamma_p, x);
rounded!(puremp_float_gamma_q_rounded, checked_gamma_q, x);
rounded!(
    puremp_float_lower_incomplete_gamma_rounded,
    checked_lower_incomplete_gamma,
    x
);
rounded!(
    puremp_float_upper_incomplete_gamma_rounded,
    checked_upper_incomplete_gamma,
    x
);
rounded!(
    puremp_float_regularized_beta_rounded,
    checked_regularized_beta,
    b,
    x
);
rounded!(
    puremp_float_regularized_beta_complement_rounded,
    checked_regularized_beta_complement,
    b,
    x
);
rounded!(
    puremp_float_incomplete_beta_rounded,
    checked_incomplete_beta,
    b,
    x
);

nearest!(puremp_float_erf_inv, erf_inv);
nearest!(puremp_float_erfc_inv, erfc_inv);
nearest!(puremp_float_gamma_p, gamma_p, b);
nearest!(puremp_float_gamma_q, gamma_q, b);
nearest!(
    puremp_float_lower_incomplete_gamma,
    lower_incomplete_gamma,
    b
);
nearest!(
    puremp_float_upper_incomplete_gamma,
    upper_incomplete_gamma,
    b
);
nearest!(puremp_float_regularized_beta, regularized_beta, b, c);
nearest!(
    puremp_float_regularized_beta_complement,
    regularized_beta_complement,
    b,
    c
);
nearest!(puremp_float_incomplete_beta, incomplete_beta, b, c);

macro_rules! constant {
    ($name:ident,$method:ident) => {
        #[doc=concat!("Returns the constant via [`Float::",stringify!($method),"`], or null on error.")]
        #[unsafe(no_mangle)]
        pub extern "C" fn $name(precision: u64, rounding: c_int) -> *mut PurempFloat {
            catch_pointer(|| {
                if precision == 0 || precision >= 1 << 30 || !(0..=4).contains(&rounding) {
                    return None;
                }
                Float::$method(precision, rounding_from_c(rounding))
                    .ok()
                    .map(flt_handle)
            })
        }
    };
}
rounded!(puremp_float_gamma, checked_gamma);
rounded!(puremp_float_ln_gamma, checked_ln_gamma);
rounded!(puremp_float_zeta, checked_zeta);
constant!(puremp_float_e, checked_e);
constant!(puremp_float_ln2, checked_ln2);
constant!(puremp_float_euler_gamma, checked_euler_gamma);
constant!(puremp_float_catalan, checked_catalan);
constant!(puremp_float_pi_machin, checked_pi_machin);
constant!(puremp_float_pi_chudnovsky, checked_pi_chudnovsky);
constant!(puremp_float_tau, checked_tau);
constant!(puremp_float_sqrt_pi, checked_sqrt_pi);
constant!(puremp_float_inv_pi, checked_inv_pi);
constant!(puremp_float_golden_ratio, checked_golden_ratio);
constant!(puremp_float_apery, checked_apery);
constant!(puremp_float_glaisher, checked_glaisher);
constant!(puremp_float_khinchin, checked_khinchin);
