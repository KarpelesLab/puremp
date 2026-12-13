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
