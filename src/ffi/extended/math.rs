//! Scalar numerical functions with explicit precision.
use super::*;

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
    ($name:ident, $method:ident, $order:ty) => {
        operation! {
            #[doc=concat!("Finite-input version of [`Float::", stringify!($method), "`].")]
            fn $name(a: PurempFloat; order:$order, precision:u64, rounding:c_int) -> PurempFloat {
                if precision == 0 || precision >= 1<<30 || !(0..=4).contains(&rounding) { return None; }
                a.$method(order, precision, rounding_from_c(rounding)).ok()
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

// Safety: each non-null array holds len readable pointers, each null or a
// live handle for the duration of the call. References stay in this scope.
unsafe fn reduce_handles(
    xs: *const *const PurempFloat,
    ys: Option<*const *const PurempFloat>,
    len: usize,
    p: u64,
    rounding: c_int,
) -> *mut PurempFloat {
    catch_pointer(|| {
        if p == 0
            || p >= 1 << 30
            || !(0..=4).contains(&rounding)
            || len > isize::MAX as usize / size_of::<*const PurempFloat>()
        {
            return None;
        }
        let borrow = |ptr: *const *const PurempFloat| {
            let mut refs = alloc::vec::Vec::new();
            if len != 0 {
                if ptr.is_null() {
                    return None;
                }
                refs.try_reserve_exact(len).ok()?;
                // SAFETY: The caller guarantees array validity and handle lifetimes.
                for &handle in unsafe { core::slice::from_raw_parts(ptr, len) } {
                    refs.push(&unsafe { handle.as_ref() }?.0);
                }
            }
            Some(refs)
        };
        let x = borrow(xs)?;
        let y = match ys {
            Some(ptr) => Some(borrow(ptr)?),
            None => None,
        };
        let (value, _) =
            Float::reduce(&x, y.as_deref(), p, rounding_from_c(rounding), true).ok()?;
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
    unsafe { reduce_handles(xs, None, len, precision, rounding) }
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
    unsafe { reduce_handles(xs, Some(ys), len, precision, rounding) }
}

rounded!(puremp_float_exp2, checked_exp2);
rounded!(puremp_float_expm1, checked_expm1);
rounded!(puremp_float_log2, checked_log2);
rounded!(puremp_float_log1p, checked_log1p);
rounded!(puremp_float_sinpi, checked_sinpi);
rounded!(puremp_float_cospi, checked_cospi);
rounded!(puremp_float_asin, checked_asin);
rounded!(puremp_float_acos, checked_acos);
rounded!(puremp_float_atan, checked_atan);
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
